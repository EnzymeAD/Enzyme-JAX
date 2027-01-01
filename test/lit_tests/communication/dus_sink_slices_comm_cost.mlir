// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// The slices move no data and the DUS moves one row: one collective. Widened,
// each input would be rotated by a row: two collectives. The update is left
// alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_moving_dus_over_two_rotations(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_moving_dus_over_two_rotations
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<14xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// The same for a pad, which `PadSinkSlicesComm` sinks into: the slices move no
// data and the pad moves one row, one collective. Widened, each input would
// be rotated by a row: two collectives. The pad is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_moving_pad_over_two_rotations(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %p = stablehlo.pad %u, %c0, low = [2], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
  return %p : tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_moving_pad_over_two_rotations
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<14xf32>
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[U]], %{{.+}}, low = [2], high = [0], interior = [0]
// CHECK-NEXT: return %[[P]]

// -----

// The two shifted reads of the concatenate move a row of four elements each:
// two collectives. Recomputed on the shifted windows, each operand of the
// concatenate would be read at two windows, a row of two elements each: four
// collectives for as many elements. The update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_shifted_reads_of_concat(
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

// CHECK-LABEL: func.func @keep_shifted_reads_of_concat
// CHECK: %[[V:.+]] = stablehlo.concatenate
// CHECK-NOT: stablehlo.concatenate
// CHECK: %[[SL:.+]] = stablehlo.slice %[[V]] [0:14, 0:4]
// CHECK-NEXT: %[[SR:.+]] = stablehlo.slice %[[V]] [2:16, 0:4]
// CHECK-NEXT: %[[SUM:.+]] = stablehlo.add %[[SL]], %[[SR]]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SUM]]
// CHECK-NEXT: return %[[D]]

// -----

// Nothing moves along the first dimension, where the window is centred, and
// the rotation along the second one exchanges a column of 14 elements.
// Widened, it would exchange a column of 16: as many collectives, for more
// elements. The update is left alone.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @keep_narrow_rotation(
    %dst: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %sa = stablehlo.slice %a [1:15, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>) -> tensor<14x16xf32>
  %r:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%sa) {backend_config = "dimension=1,left_amount=1,right_amount=0,bufferize=0", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>, <@mesh, [{"x"}, {"y"}]>]>} : (tensor<14x16xf32>) -> (tensor<14x16xf32>, tensor<14x16xf32>)
  %d = stablehlo.dynamic_update_slice %dst, %r#0, %c1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>, tensor<14x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @keep_narrow_rotation
// CHECK: %[[SA:.+]] = stablehlo.slice %arg1 [1:15, 0:16]
// CHECK-NEXT: %[[R:.+]]:2 = stablehlo.custom_call @_SPMDInternalOp_MultiRotate(%[[SA]]) {{.+}} : (tensor<14x16xf32>) -> (tensor<14x16xf32>, tensor<14x16xf32>)
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[R]]#0
// CHECK-NEXT: return %[[D]]

// -----

// Both slices and the DUS move a row: three collectives. `%narrow` cannot be
// widened and is padded instead, which moves two rows: one collective, for
// fewer elements.
sdy.mesh @mesh = <["x"=2]>
func.func @sharded_fallback_pad_that_pays(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s0 = stablehlo.slice %narrow [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %s1 = stablehlo.slice %wide [1:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<12xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @sharded_fallback_pad_that_pays
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [-1], high = [3], interior = [0]
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[P]], %arg2 {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [1:13]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// The slices move no data and the DUS moves one row: one collective. Neither
// input can be widened, and the pad of each would move a row: two collectives.
// The update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @no_sharded_fallback_pads_that_move_more(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %u = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @no_sharded_fallback_pads_that_move_more
// CHECK-NOT: stablehlo.pad
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<14xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// Nothing moves here, and nothing does once `%narrow` is padded: each device
// pads its own rows.
sdy.mesh @mesh = <["x"=2]>
func.func @sharded_fallback_pad_that_moves_no_data(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s0 = stablehlo.slice %narrow [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %s1 = stablehlo.slice %wide [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @sharded_fallback_pad_that_moves_no_data
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[P]], %arg2
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// A replicated (unsharded) narrower input: its pad moves no data either.
sdy.mesh @mesh = <["x"=2]>
func.func @unsharded_fallback_pad(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %narrow: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %wide: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %s0 = stablehlo.slice %narrow [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<14xf32>) -> tensor<14xf32>
  %s1 = stablehlo.slice %wide [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @unsharded_fallback_pad
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<16xf32>
// CHECK-NEXT: %[[ADD:.+]] = stablehlo.add %[[P]], %arg2
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [1:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// `%sb`, `%l` and the DUS move a row each: three collectives. Computed on
// the DUS's window, `%t` reads `%a` at [0:16] and [1:17], two collectives that
// move three rows between them.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_update_whose_reads_go(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %sa = stablehlo.slice %a [3:17] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %a [4:18] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %t = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %l = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u = stablehlo.negate %l {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @sink_update_whose_reads_go
// CHECK: %[[SA:.+]] = stablehlo.slice %arg1 [0:16]
// CHECK-NEXT: %[[SB:.+]] = stablehlo.slice %arg1 [1:17]
// CHECK-NEXT: %[[T:.+]] = stablehlo.add %[[SA]], %[[SB]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[U:.+]] = stablehlo.negate %[[T]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[U]] [3:15]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// The same update, but `%t` is a function result as well. A copy of `%t` on
// the DUS's window does not contain `%t`, which stays with its two reads of
// `%a`: sinking the update would replace `%l` and the DUS only, by the two
// reads of the copy, and compute `%t` twice. The update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_whose_reads_stay(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<14xf32>) {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %sa = stablehlo.slice %a [3:17] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %a [4:18] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %t = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %l = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u = stablehlo.negate %l {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %t : tensor<16xf32>, tensor<14xf32>
}

// CHECK-LABEL: func.func @keep_update_whose_reads_stay
// CHECK: %[[SA:.+]] = stablehlo.slice %arg1 [3:17]
// CHECK-NEXT: %[[SB:.+]] = stablehlo.slice %arg1 [4:18]
// CHECK-NEXT: %[[T:.+]] = stablehlo.add %[[SA]], %[[SB]]
// CHECK-NEXT: %[[L:.+]] = stablehlo.slice %[[T]] [0:12]
// CHECK-NEXT: %[[U:.+]] = stablehlo.negate %[[L]]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]], %[[T]]

// -----

// Two anchors sharing `%t` on shifted windows: the pattern visits anchors from
// the last up, so when `%d1` is judged, `%t`'s other user `%l0` sits before
// `%d1` (in an anchor yet to be sunk) and does not block sinking `%d1`; then
// `%d0` sinks as well and `%t` dies.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_two_updates_sharing_shifted_intermediate(
    %dst0: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %dst1: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>) {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %sa = stablehlo.slice %a [3:17] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %sb = stablehlo.slice %a [4:18] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>) -> tensor<14xf32>
  %t = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %l0 = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u0 = stablehlo.negate %l0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d0 = stablehlo.dynamic_update_slice %dst0, %u0, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  %l1 = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u1 = stablehlo.abs %l1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d1 = stablehlo.dynamic_update_slice %dst1, %u1, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d0, %d1 : tensor<16xf32>, tensor<16xf32>
}

// CHECK-LABEL: func.func @sink_two_updates_sharing_shifted_intermediate
// CHECK-NOT: tensor<14xf32>
// CHECK: %[[SA:.+]] = stablehlo.slice %arg2 [0:16]
// CHECK-NEXT: %[[SB:.+]] = stablehlo.slice %arg2 [1:17]
// CHECK-NEXT: %{{.+}} = stablehlo.add %[[SA]], %[[SB]] {{.+}}: tensor<16xf32>
// CHECK: %[[U0:.+]] = stablehlo.negate %{{.+}} : tensor<16xf32>
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %[[U0]] [3:15]
// CHECK-NEXT: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S0]]
// CHECK-NEXT: %[[U1:.+]] = stablehlo.abs %{{.+}} : tensor<16xf32>
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[U1]] [3:15]
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg1, %[[S1]]
// CHECK-NEXT: return %[[D0]], %[[D1]]

// -----

// `%t` is read at two windows: `[0:12]` (shifted, cannot be recomputed because
// `%p` is a pad, so widening falls back to padding `%t` itself) and `[1:13]`
// (non-shifted, widens `%t` and `%p`). Because the created fallback pad still
// reads `%t`, `%t` and its moving read `%sb` stay and are not credited against
// the two created pads: the update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_created_pad_reads_intermediate(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %p = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %sb = stablehlo.slice %b [2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %t = stablehlo.add %p, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %l0 = stablehlo.slice %t [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %l1 = stablehlo.slice %t [1:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %u = stablehlo.add %l0, %l1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_update_when_created_pad_reads_intermediate
// CHECK: %[[P:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0]
// CHECK-NEXT: %[[SB:.+]] = stablehlo.slice %arg2 [2:16]
// CHECK-NEXT: %[[T:.+]] = stablehlo.add %[[P]], %[[SB]] {{.+}}: tensor<14xf32>
// CHECK-NEXT: %[[L0:.+]] = stablehlo.slice %[[T]] [0:12]
// CHECK-NEXT: %[[L1:.+]] = stablehlo.slice %[[T]] [1:13]
// CHECK-NEXT: %[[U:.+]] = stablehlo.add %[[L0]], %[[L1]]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// `%v1` and `%v2` are also function results after the DUS. As written: one
// collective (the DUS). Sinking would rotate `%a` and hand each returned
// intermediate a moving slice of its wide version (three collectives). Because
// redirect slices for users after the anchor are charged, the update is left
// alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_redirect_slices_after_anchor_cost_more(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<14xf32>, tensor<14xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %v1 = stablehlo.negate %sa {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %v2 = stablehlo.abs %sa {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %u = stablehlo.add %v1, %v2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %v1, %v2 : tensor<16xf32>, tensor<14xf32>, tensor<14xf32>
}

// CHECK-LABEL: func.func @keep_update_when_redirect_slices_after_anchor_cost_more
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[SA:.+]] = stablehlo.slice %arg1 [1:15]
// CHECK-NEXT: %[[V1:.+]] = stablehlo.negate %[[SA]]
// CHECK-NEXT: %[[V2:.+]] = stablehlo.abs %[[SA]]
// CHECK-NEXT: %[[U:.+]] = stablehlo.add %[[V1]], %[[V2]]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]], %[[V1]], %[[V2]]

// -----

// A window that is narrow along both dimensions, and `%v` is a function
// result as well. The slice and the DUS move a column each: two collectives.
// Sunk, the update reads `%a` whole, and the one read left is the slice of
// the wide `%v` that the result keeps.
sdy.mesh @mesh = <["x"=2, "y"=2]>
func.func @sink_2d_update_with_returned_intermediate(
    %dst: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> (tensor<16x16xf32>, tensor<14x14xf32>) {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %sa = stablehlo.slice %a [1:15, 2:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>) -> tensor<14x14xf32>
  %v = stablehlo.negate %sa {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<14x14xf32>
  %u = stablehlo.abs %v {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<14x14xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c1, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<16x16xf32>, tensor<14x14xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d, %v : tensor<16x16xf32>, tensor<14x14xf32>
}

// CHECK-LABEL: func.func @sink_2d_update_with_returned_intermediate
// CHECK: %[[V:.+]] = stablehlo.negate %arg1 {{.+}}: tensor<16x16xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.slice %[[V]] [1:15, 2:16]
// CHECK-NEXT: %[[U:.+]] = stablehlo.abs %[[V]] {{.+}}: tensor<16x16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[U]] [1:15, 2:16]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]], %[[R]]

// -----

// `%ext` has both a `slice` user (`[2:14]`) and a negative-low `pad` user
// (`low=[-3], high=[1]`) that exchange halos in the same direction (reading
// from shard 1 on shard 0). Widening `%ext` for the zero-comm DUS at offset 3
// saves nothing and emits a redirect slice `[3:17]`: XLA folds the `slice`
// onto the wide tensor while leaving the `pad` on the redirected slice,
// splitting their roots in `CollectivePermuteCSE`. The update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_redirect_splits_slice_and_pad_halos(
    %dst: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<20xf32>, tensor<12xf32>, tensor<12xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %p = stablehlo.pad %ext, %c0f, low = [-3], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>, tensor<14xf32>, tensor<i32>) -> tensor<20xf32>
  return %d, %s, %p : tensor<20xf32>, tensor<12xf32>, tensor<12xf32>
}

// CHECK-LABEL: func.func @keep_update_when_redirect_splits_slice_and_pad_halos
// CHECK: %[[EXT:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [2:14]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [-3], high = [1], interior = [0]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[EXT]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// Same as above, except the `slice` (`[0:12]`, reading from shard 0 on shard 1)
// and the `pad` (`low=[-3], high=[1]`, reading from shard 1 on shard 0) move
// halos in opposite directions, so there is no CSE subsumption to lose.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_when_slice_and_pad_halos_move_opposite_directions(
    %dst: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<20xf32>, tensor<12xf32>, tensor<12xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %p = stablehlo.pad %ext, %c0f, low = [-3], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>, tensor<14xf32>, tensor<i32>) -> tensor<20xf32>
  return %d, %s, %p : tensor<20xf32>, tensor<12xf32>, tensor<12xf32>
}

// CHECK-LABEL: func.func @sink_when_slice_and_pad_halos_move_opposite_directions
// CHECK: %[[WIDE:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [4], high = [4], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<20xf32>
// CHECK-NEXT: %[[EXT:.+]] = stablehlo.slice %[[WIDE]] [3:17]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [0:12]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [-3], high = [1], interior = [0]
// CHECK-NEXT: %[[UPD:.+]] = stablehlo.slice %[[WIDE]] [3:17]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[UPD]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// A non-negative splat `pad` (`%p0`) sitting before another `PadSinkSlicesComm`
// anchor (`%p1`) in the same block will itself be rewritten to a `select` on
// bottom-up visitation, so it must not be charged as a staying `PadOp` against
// `%s` when sinking `%p1`.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_when_earlier_pad_is_pending_anchor(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<16xf32>, tensor<13xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.slice %a [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %sb = stablehlo.slice %b [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %u = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<15xf32>
  %s = stablehlo.slice %u [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>) -> tensor<13xf32>
  %p0 = stablehlo.pad %u, %c0f, low = [1], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  %p1 = stablehlo.pad %u, %c0f, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  return %p0, %p1, %s : tensor<16xf32>, tensor<16xf32>, tensor<13xf32>
}

// CHECK-LABEL: func.func @sink_when_earlier_pad_is_pending_anchor
// CHECK-NOT: stablehlo.pad
// CHECK: %[[P0:.+]] = stablehlo.select
// CHECK-NOT: stablehlo.pad
// CHECK: %[[P1:.+]] = stablehlo.select
// CHECK-NEXT: return %[[P0]], %[[P1]],

// -----

// `%p` stays a pad, so it keeps the redirect slice `[2:16]` of the wide pad
// alive, and that slice moves a row from shard 1 that the narrow program does
// not move. With the wide pad's own row, that is two collectives against the
// one of the narrow DUS: the update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_pad_keeps_redirect_slice(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<12xf32>, tensor<12xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %p = stablehlo.pad %ext, %c0f, low = [2], high = [-4], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d, %s, %p : tensor<16xf32>, tensor<12xf32>, tensor<12xf32>
}

// CHECK-LABEL: func.func @keep_update_when_pad_keeps_redirect_slice
// CHECK: %[[EXT:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [0:12]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [2], high = [-4], interior = [0]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[EXT]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// `%s` and `%p` come after the DUS, so the redirect slice `[1:14]` of the
// wide pad is charged as a read of its own: it moves one row from shard 1, the
// side `%s` and `%p` read from. Once folded onto the wide pad, `%s` shares
// that exchange, so `%p` reading the redirect slice adds no collective. The
// pad of `%a` and the DUS, a collective each, become that one read: the update
// is sunk.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_when_redirect_read_covers_folded_slice(
    %dst: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<14xf32>, tensor<11xf32>, tensor<11xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [2:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>) -> tensor<11xf32>
  %p = stablehlo.pad %ext, %c0f, low = [-3], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>, tensor<f32>) -> tensor<11xf32>
  return %d, %s, %p : tensor<14xf32>, tensor<11xf32>, tensor<11xf32>
}

// CHECK-LABEL: func.func @sink_when_redirect_read_covers_folded_slice
// CHECK: %[[WIDE:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
// CHECK-NEXT: %[[EXT:.+]] = stablehlo.slice %[[WIDE]] [1:14]
// CHECK-NEXT: %[[UPD:.+]] = stablehlo.slice %[[WIDE]] [1:14]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[UPD]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [2:13]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [-3], high = [1], interior = [0]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// Readers after a DUS at offset 0: the redirect slice `[0:13]` of the wide pad
// moves no data, so nothing covers the two rows that the folded `%s` reads
// from shard 0, the side `%p` reads from too. Splitting them costs a collective
// more than narrow: the update is left alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_readers_after_anchor_split_halos(
    %dst: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<14xf32>, tensor<9xf32>, tensor<12xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [0:9] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>) -> tensor<9xf32>
  %p = stablehlo.pad %ext, %c0f, low = [1], high = [-2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>, tensor<f32>) -> tensor<12xf32>
  return %d, %s, %p : tensor<14xf32>, tensor<9xf32>, tensor<12xf32>
}

// CHECK-LABEL: func.func @keep_update_when_readers_after_anchor_split_halos
// CHECK: %[[EXT:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [0], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<13xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[EXT]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [0:9]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [1], high = [-2], interior = [0]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// An earlier non-negative splat pad (`low=[0], high=[16]`, growing 14 to 30)
// exceeds `dus_sink_slices_max_extra_percent` (default 100), so
// `PadSinkSlicesComm` will not rewrite it. It is not exempted and charges the
// split collective against `%s`, keeping the update narrow.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_update_when_earlier_pad_exceeds_extra_bound(
    %dst: tensor<20xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<20xf32>, tensor<12xf32>, tensor<30xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<12xf32>
  %p = stablehlo.pad %ext, %c0f, low = [0], high = [16], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<f32>) -> tensor<30xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<20xf32>, tensor<14xf32>, tensor<i32>) -> tensor<20xf32>
  return %d, %s, %p : tensor<20xf32>, tensor<12xf32>, tensor<30xf32>
}

// CHECK-LABEL: func.func @keep_update_when_earlier_pad_exceeds_extra_bound
// CHECK: %[[EXT:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [2:14]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [0], high = [16], interior = [0]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[EXT]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// Readers after the DUS where the redirect read `[1:14]` covers the folded
// slice `[5:14]`'s collective on the wide pad, saving a collective (2 narrow
// vs 1 wide) at the cost of one additional halo row in the existing exchange.
// Because split-root charging counts collectives only, the rewrite proceeds.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_when_redirect_covers_folded_slice_with_extra_row(
    %dst: tensor<14xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<12xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<14xf32>, tensor<9xf32>, tensor<11xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xf32>, tensor<f32>) -> tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s = stablehlo.slice %ext [4:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>) -> tensor<9xf32>
  %p = stablehlo.pad %ext, %c0f, low = [-3], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>, tensor<f32>) -> tensor<11xf32>
  return %d, %s, %p : tensor<14xf32>, tensor<9xf32>, tensor<11xf32>
}

// CHECK-LABEL: func.func @sink_when_redirect_covers_folded_slice_with_extra_row
// CHECK: %[[WIDE:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [1], high = [1], interior = [0] {{.+}}: (tensor<12xf32>, tensor<f32>) -> tensor<14xf32>
// CHECK-NEXT: %[[EXT:.+]] = stablehlo.slice %[[WIDE]] [1:14]
// CHECK-NEXT: %[[UPD:.+]] = stablehlo.slice %[[WIDE]] [1:14]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[UPD]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [4:13]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [-3], high = [1], interior = [0]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// `%s` has a stride in the unsharded second dimension, so XLA's algebraic
// simplifier will not fold it onto the wide pad; both `%s` and `%p` stay on
// the redirect slice and there is no split collective to charge.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_when_slice_is_strided_in_other_dim(
    %dst: tensor<20x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %a: tensor<12x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<20x4xf32>, tensor<12x2xf32>, tensor<12x4xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [1, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<12x4xf32>, tensor<f32>) -> tensor<14x4xf32>
  %s = stablehlo.slice %ext [2:14, 0:4:2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<14x4xf32>) -> tensor<12x2xf32>
  %p = stablehlo.pad %ext, %c0f, low = [-3, 0], high = [1, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<14x4xf32>, tensor<f32>) -> tensor<12x4xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c3, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<20x4xf32>, tensor<14x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  return %d, %s, %p : tensor<20x4xf32>, tensor<12x2xf32>, tensor<12x4xf32>
}

// CHECK-LABEL: func.func @sink_when_slice_is_strided_in_other_dim
// CHECK: %[[WIDE:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [4, 0], high = [4, 0], interior = [0, 0] {{.+}}: (tensor<12x4xf32>, tensor<f32>) -> tensor<20x4xf32>
// CHECK-NEXT: %[[EXT:.+]] = stablehlo.slice %[[WIDE]] [3:17, 0:4]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [2:14, 0:4:2]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [-3, 0], high = [1, 0], interior = [0, 0]
// CHECK-NEXT: %[[UPD:.+]] = stablehlo.slice %[[WIDE]] [3:17, 0:4]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[UPD]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// Four devices: `%s` reads from both sides across the four shards (shard 0
// reads from shard 1; shard 3 reads from shard 2), while `%p` reads from
// lower-indexed shards across interior and outer shards. The zero-comm
// redirect `[0:27]` of `tensor<28xf32>` would split the lower-shard exchange,
// so the update is left alone.
sdy.mesh @mesh = <["x"=4]>
func.func @keep_update_four_devices_split_halos(
    %dst: tensor<28xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<25xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<28xf32>, tensor<24xf32>, tensor<24xf32>) {
  %c0f = stablehlo.constant dense<0.0> : tensor<f32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %ext = stablehlo.pad %a, %c0f, low = [0], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<25xf32>, tensor<f32>) -> tensor<27xf32>
  %s = stablehlo.slice %ext [2:26] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<27xf32>) -> tensor<24xf32>
  %p = stablehlo.pad %ext, %c0f, low = [1], high = [-4], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<27xf32>, tensor<f32>) -> tensor<24xf32>
  %d = stablehlo.dynamic_update_slice %dst, %ext, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<28xf32>, tensor<27xf32>, tensor<i32>) -> tensor<28xf32>
  return %d, %s, %p : tensor<28xf32>, tensor<24xf32>, tensor<24xf32>
}

// CHECK-LABEL: func.func @keep_update_four_devices_split_halos
// CHECK: %[[EXT:.+]] = stablehlo.pad %arg1, %{{.+}}, low = [0], high = [2], interior = [0] {{.+}}: (tensor<25xf32>, tensor<f32>) -> tensor<27xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[EXT]] [2:26]
// CHECK-NEXT: %[[P:.+]] = stablehlo.pad %[[EXT]], %{{.+}}, low = [1], high = [-4], interior = [0]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[EXT]]
// CHECK-NEXT: return %[[D]], %[[S]], %[[P]]

// -----

// `%sa` moves no data and has a user after the pad. A slice `[1:16]` of the
// rotation that the pad is widened onto would read across devices in its place,
// so that user keeps `%sa`.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_cheap_slice_unredirected(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<16xf32>, tensor<15xf32>) {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %sa = stablehlo.slice %a [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %sb = stablehlo.slice %b [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %u = stablehlo.add %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<15xf32>
  %p = stablehlo.pad %u, %c0, low = [1], high = [0], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  return %p, %sa : tensor<16xf32>, tensor<15xf32>
}

// CHECK-LABEL: func.func @keep_cheap_slice_unredirected
// CHECK: %[[SA:.+]] = stablehlo.slice %arg0 [0:15]
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 15 : i32, dimension = 0 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[ROT]], %arg1 {{.+}}: tensor<16xf32>
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[ADD]], %{{.+}}
// CHECK: return %[[SEL]], %[[SA]]

// -----

// Padding a non-wrapping slice `[0:15]` of `rotate(%a, 1)` with `low=[3],
// high=[2]` moves a row if padded on the rotation (`low=[3], high=[1]`), but
// moves no data when the rotation is absorbed into `pad(%a, low=[2], high=[2])`.
sdy.mesh @mesh = <["x"=2]>
func.func @unwrap_rotate_in_pad_fallback(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<20xf32> {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %r = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %r [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %p = stablehlo.pad %s, %c0, low = [3], high = [2], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<20xf32>
  return %p : tensor<20xf32>
}

// CHECK-LABEL: func.func @unwrap_rotate_in_pad_fallback
// CHECK: %[[PAD:.+]] = stablehlo.pad %arg0, %{{.+}}, low = [2], high = [2], interior = [0] {{.+}}: (tensor<16xf32>, tensor<f32>) -> tensor<20xf32>
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[PAD]], %{{.+}}
// CHECK: return %[[SEL]]

// -----

// When padding the rotated operand (`low=[2], high=[2]`) already moves no data
// while unwrapping to `%a` (`low=[1], high=[3]`) would move a row, keep the
// rotation in the pad fallback.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_rotate_in_pad_fallback_when_cheaper(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<20xf32> {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %r = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %r [0:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %p = stablehlo.pad %s, %c0, low = [2], high = [3], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<20xf32>
  return %p : tensor<20xf32>
}

// CHECK-LABEL: func.func @keep_rotate_in_pad_fallback_when_cheaper
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[PAD:.+]] = stablehlo.pad %[[ROT]], %{{.+}}, low = [2], high = [2], interior = [0] {{.+}}: (tensor<16xf32>, tensor<f32>) -> tensor<20xf32>
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[PAD]], %{{.+}}
// CHECK: return %[[SEL]]

// -----

// When absorbing the rotation places the widened window `[0, 15)` strictly
// inside the unrotated operand `tensor<16xf32>`, emit a plain `slice` rather
// than a negative-edge `pad`.
sdy.mesh @mesh = <["x"=2]>
func.func @unwrap_rotate_in_pad_fallback_to_slice(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<15xf32> {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %r = "enzymexla.rotate"(%a) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
  %s = stablehlo.slice %r [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %p = stablehlo.pad %s, %c0, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<13xf32>, tensor<f32>) -> tensor<15xf32>
  return %p : tensor<15xf32>
}

// CHECK-LABEL: func.func @unwrap_rotate_in_pad_fallback_to_slice
// CHECK-NOT: enzymexla.rotate
// CHECK-NOT: stablehlo.pad
// CHECK: %[[SL:.+]] = stablehlo.slice %arg0 [0:15]
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[SL]], %{{.+}}
// CHECK: return %[[SEL]]

// -----

// One slice moves a row and the DUS two: two collectives, three rows. Widened,
// `%a` is rotated to the right by three rows and by two, which `rotate_spmd`
// turns into one call that exchanges three rows: one collective. The update is
// sunk.
sdy.mesh @mesh = <["x"=2]>
func.func @sink_over_created_rotations_one_way(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %s0 = stablehlo.slice %a [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %s1 = stablehlo.slice %a [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @sink_over_created_rotations_one_way
// CHECK-DAG: %[[R0:.+]] = "enzymexla.rotate"(%arg1) <{amount = 13 : i32, dimension = 0 : i32}>
// CHECK-DAG: %[[R1:.+]] = "enzymexla.rotate"(%arg1) <{amount = 14 : i32, dimension = 0 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[R0]], %[[R1]] {{.+}}: tensor<16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [3:16]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]

// -----

// One slice moves two rows and the DUS one: two collectives. Widened, `%a` is
// rotated by a row to the right and by a row to the left, a collective each
// even in one call, and `%b` by a row: three collectives. The update is left
// alone.
sdy.mesh @mesh = <["x"=2]>
func.func @keep_over_created_rotations_both_ways(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %s0 = stablehlo.slice %a [1:11] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<10xf32>
  %s1 = stablehlo.slice %a [3:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<10xf32>
  %sb = stablehlo.slice %b [3:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<10xf32>
  %t = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<10xf32>
  %u = stablehlo.add %t, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<10xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<10xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_over_created_rotations_both_ways
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[T:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<10xf32>
// CHECK-NEXT: %[[U:.+]] = stablehlo.add %[[T]], %{{.+}} : tensor<10xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// With four devices, the rotations of `%a` by ten and eleven rows are further
// than a shard either way: `rotate_spmd` does not turn them into such a call,
// and they are charged one each as before, two collectives of four rows each.
// The slices and the DUS are charged six rows in three collectives. The update
// is left alone.
sdy.mesh @mesh = <["x"=4]>
func.func @keep_over_created_rotations_beyond_a_shard(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c6 = stablehlo.constant dense<6> : tensor<i32>
  %s0 = stablehlo.slice %a [0:8] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<8xf32>
  %s1 = stablehlo.slice %a [1:9] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<8xf32>
  %u = stablehlo.add %s0, %s1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c6 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<8xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @keep_over_created_rotations_beyond_a_shard
// CHECK-NOT: enzymexla.rotate
// CHECK: %[[U:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<8xf32>
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[U]]
// CHECK-NEXT: return %[[D]]

// -----

// The rotations of the slice by one and by two columns go: two collectives,
// three columns of fifteen rows. The rotations of `%a` that replace them are
// one call that exchanges two columns of sixteen rows. The update is sunk: the
// rotations that go are charged one each, although they too would be one call.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @sink_over_rotations_of_widened_value(
    %dst: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %a: tensor<16x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<16x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %s = stablehlo.slice %a [0:15, 0:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>) -> tensor<15x16xf32>
  %r1 = "enzymexla.rotate"(%s) <{amount = 1 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<15x16xf32>) -> tensor<15x16xf32>
  %r2 = "enzymexla.rotate"(%s) <{amount = 2 : i32, dimension = 1 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<15x16xf32>) -> tensor<15x16xf32>
  %u = stablehlo.add %r1, %r2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<15x16xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c0, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<16x16xf32>, tensor<15x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
  return %d : tensor<16x16xf32>
}

// CHECK-LABEL: func.func @sink_over_rotations_of_widened_value
// CHECK-DAG: %[[R1:.+]] = "enzymexla.rotate"(%arg1) <{amount = 1 : i32, dimension = 1 : i32}>
// CHECK-DAG: %[[R2:.+]] = "enzymexla.rotate"(%arg1) <{amount = 2 : i32, dimension = 1 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[R1]], %[[R2]] {{.+}}: tensor<16x16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[ADD]] [0:15, 0:16]
// CHECK-NEXT: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D]]
