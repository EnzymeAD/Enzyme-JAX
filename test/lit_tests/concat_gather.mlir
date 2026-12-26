// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=concat_gather" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s --check-prefix=TD

// Full-dimension contiguous gather concat (GESMExchange 3-channel shape):
// fuses 3 gathers at dim0 = 0, 1, 2 into 1 gather with slice_sizes = [3, 1, 1]
// and drops dim0 from start_index_map.
func.func @concat_gather_full_dim(%pbuf: tensor<3x30x40xf64>, %j: tensor<1x22x54x1xi64>, %i: tensor<1x22x54x1xi64>) -> tensor<3x22x54xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<1x22x54x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x22x54x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<1x22x54x1xi64>
  %idx0 = stablehlo.concatenate %c0, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %idx1 = stablehlo.concatenate %c1, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %idx2 = stablehlo.concatenate %c2, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %g0 = "stablehlo.gather"(%pbuf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g1 = "stablehlo.gather"(%pbuf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g2 = "stablehlo.gather"(%pbuf, %idx2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %res = stablehlo.concatenate %g0, %g1, %g2, dim = 0 : (tensor<1x22x54xf64>, tensor<1x22x54xf64>, tensor<1x22x54xf64>) -> tensor<3x22x54xf64>
  return %res : tensor<3x22x54xf64>
}

// CHECK-LABEL: func.func @concat_gather_full_dim
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [0]
// CHECK-SAME: collapsed_slice_dims = [1, 2]
// CHECK-SAME: start_index_map = [1, 2]
// CHECK-SAME: index_vector_dim = 2
// CHECK-SAME: slice_sizes = array<i64: 3, 1, 1>
// CHECK-SAME: (tensor<3x30x40xf64>, tensor<22x54x2xi64>) -> tensor<3x22x54xf64>
// CHECK-NOT: stablehlo.gather

// TD-LABEL: func.func @concat_gather_full_dim
// TD: "stablehlo.gather"
// TD-SAME: slice_sizes = array<i64: 3, 1, 1>
// TD-NOT: stablehlo.concatenate {{.*}} -> tensor<3x22x54xf64>

// -----

// Partial contiguous slice [1, 2] via unit-inserting reshapes: keeps dim0
// start = 1 in start_index_map with slice_sizes = [2, 1].
func.func @concat_gather_partial_reshaped(%buf: tensor<5x10xf64>, %i: tensor<4x1xi64>) -> tensor<4x2xf64> {
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x1xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %idx2 = stablehlo.concatenate %c2, %i, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %g2 = "stablehlo.gather"(%buf, %idx2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %r1 = stablehlo.reshape %g1 : (tensor<4xf64>) -> tensor<4x1xf64>
  %r2 = stablehlo.reshape %g2 : (tensor<4xf64>) -> tensor<4x1xf64>
  %res = stablehlo.concatenate %r1, %r2, dim = 1 : (tensor<4x1xf64>, tensor<4x1xf64>) -> tensor<4x2xf64>
  return %res : tensor<4x2xf64>
}

// CHECK-LABEL: func.func @concat_gather_partial_reshaped
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [1]
// CHECK-SAME: collapsed_slice_dims = [1]
// CHECK-SAME: start_index_map = [0, 1]
// CHECK-SAME: index_vector_dim = 1
// CHECK-SAME: slice_sizes = array<i64: 2, 1>
// CHECK-SAME: (tensor<5x10xf64>, tensor<4x2xi64>) -> tensor<4x2xf64>
// CHECK-NOT: stablehlo.gather

// -----

// Non-contiguous run (0, 2) must not fuse.
func.func @concat_gather_noncontiguous_bails(%buf: tensor<5x10xf64>, %i: tensor<1x4x1xi64>) -> tensor<2x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<1x4x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<1x4x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx2 = stablehlo.concatenate %c2, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g2 = "stablehlo.gather"(%buf, %idx2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %g0, %g2, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>
  return %res : tensor<2x4xf64>
}

// CHECK-LABEL: func.func @concat_gather_noncontiguous_bails
// CHECK: stablehlo.gather
// CHECK: stablehlo.gather
// CHECK: stablehlo.concatenate

// -----

// Out-of-bounds run (3, 4 on dim size 4) must not fuse because clamping of
// individual gathers (4 -> 3) differs from slice_sizes = 2 clamping (3 -> 2).
func.func @concat_gather_oob_bails(%buf: tensor<4x10xf64>, %i: tensor<1x4x1xi64>) -> tensor<2x4xf64> {
  %c3 = stablehlo.constant dense<3> : tensor<1x4x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<1x4x1xi64>
  %idx3 = stablehlo.concatenate %c3, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx4 = stablehlo.concatenate %c4, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %g3 = "stablehlo.gather"(%buf, %idx3) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g4 = "stablehlo.gather"(%buf, %idx4) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %g3, %g4, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>
  return %res : tensor<2x4xf64>
}

// CHECK-LABEL: func.func @concat_gather_oob_bails
// CHECK: stablehlo.gather
// CHECK: stablehlo.gather
// CHECK: stablehlo.concatenate

// -----

sdy.mesh @mesh = <["x"=2]>

// Sharded concat propagates its sdy.sharding onto the fused gather.
func.func @concat_gather_sharded(%pbuf: tensor<3x30x40xf64>, %j: tensor<1x22x54x1xi64>, %i: tensor<1x22x54x1xi64>) -> tensor<3x22x54xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<1x22x54x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x22x54x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<1x22x54x1xi64>
  %idx0 = stablehlo.concatenate %c0, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %idx1 = stablehlo.concatenate %c1, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %idx2 = stablehlo.concatenate %c2, %j, %i, dim = 3 : (tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>, tensor<1x22x54x1xi64>) -> tensor<1x22x54x3xi64>
  %g0 = "stablehlo.gather"(%pbuf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g1 = "stablehlo.gather"(%pbuf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g2 = "stablehlo.gather"(%pbuf, %idx2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %res = stablehlo.concatenate %g0, %g1, %g2, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>]>} : (tensor<1x22x54xf64>, tensor<1x22x54xf64>, tensor<1x22x54xf64>) -> tensor<3x22x54xf64>
  return %res : tensor<3x22x54xf64>
}

// CHECK-LABEL: func.func @concat_gather_sharded
// CHECK: "stablehlo.gather"
// CHECK-SAME: slice_sizes = array<i64: 3, 1, 1>
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}, {"x"}]>]>
// CHECK-NOT: stablehlo.gather

// -----

// Middle diffComp = 1 starting at 0 with BroadcastInDim unit-dim wrappers:
// slices components 0 and 2 around diffComp and concats them back.
func.func @concat_gather_middle_comp_broadcast(%buf: tensor<5x3x7xf64>, %i0: tensor<4x1xi64>, %i2: tensor<4x1xi64>) -> tensor<4x2xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %idx0 = stablehlo.concatenate %i0, %c0, %i2, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x3xi64>
  %idx1 = stablehlo.concatenate %i0, %c1, %i2, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x3xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<5x3x7xf64>, tensor<4x3xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 1>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<5x3x7xf64>, tensor<4x3xi64>) -> tensor<4xf64>
  %b0 = stablehlo.broadcast_in_dim %g0, dims = [0] : (tensor<4xf64>) -> tensor<4x1xf64>
  %b1 = stablehlo.broadcast_in_dim %g1, dims = [0] : (tensor<4xf64>) -> tensor<4x1xf64>
  %res = stablehlo.concatenate %b0, %b1, dim = 1 : (tensor<4x1xf64>, tensor<4x1xf64>) -> tensor<4x2xf64>
  return %res : tensor<4x2xf64>
}

// CHECK-LABEL: func.func @concat_gather_middle_comp_broadcast
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [1]
// CHECK-SAME: collapsed_slice_dims = [0, 2]
// CHECK-SAME: start_index_map = [0, 2]
// CHECK-SAME: indices_are_sorted = true
// CHECK-SAME: slice_sizes = array<i64: 1, 2, 1>
// CHECK-NOT: stablehlo.gather

// -----

// Partial-run fusion: [g(0), g(1), other] fuses g(0)+g(1) and keeps concat
// with %other while preserving mhlo.sharding.
func.func @concat_gather_partial_run_mhlo(%buf: tensor<4x10xf64>, %i: tensor<1x4x1xi64>, %other: tensor<1x4xf64>) -> tensor<3x4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<1x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x4x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %g0, %g1, %other, dim = 0 {mhlo.sharding = "{replicated}"} : (tensor<1x4xf64>, tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<3x4xf64>
  return %res : tensor<3x4xf64>
}

// CHECK-LABEL: func.func @concat_gather_partial_run_mhlo
// CHECK-SAME: (%[[BUF:.*]]: tensor<4x10xf64>, %[[IDX:.*]]: tensor<1x4x1xi64>, %[[OTHER:.*]]: tensor<1x4xf64>)
// CHECK: %[[G:.*]] = "stablehlo.gather"
// CHECK-SAME: slice_sizes = array<i64: 2, 1>
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate %[[G]], %[[OTHER]], dim = 0 {mhlo.sharding = "{replicated}"}

// -----

// INT64_MAX-1 and INT64_MAX must not overflow `start0 + 2` and fuse; and
// multi-use gathers must not be duplicated.
func.func @concat_gather_overflow_and_multiuse_bail(%buf: tensor<4x10xf64>, %i: tensor<1x4x1xi64>) -> (tensor<2x4xf64>, tensor<2x4xf64>, tensor<1x4xf64>) {
  %cmaxm1 = stablehlo.constant dense<9223372036854775806> : tensor<1x4x1xi64>
  %cmax = stablehlo.constant dense<9223372036854775807> : tensor<1x4x1xi64>
  %idxa = stablehlo.concatenate %cmaxm1, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idxb = stablehlo.concatenate %cmax, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %ga = "stablehlo.gather"(%buf, %idxa) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %gb = "stablehlo.gather"(%buf, %idxb) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res_ovf = stablehlo.concatenate %ga, %gb, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>

  %c0 = stablehlo.constant dense<0> : tensor<1x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x4x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res_multi = stablehlo.concatenate %g0, %g1, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>
  return %res_ovf, %res_multi, %g0 : tensor<2x4xf64>, tensor<2x4xf64>, tensor<1x4xf64>
}

// CHECK-LABEL: func.func @concat_gather_overflow_and_multiuse_bail
// CHECK: "stablehlo.gather"
// CHECK: "stablehlo.gather"
// CHECK: stablehlo.concatenate {{.*}} -> tensor<2x4xf64>
// CHECK: "stablehlo.gather"
// CHECK: "stablehlo.gather"
// CHECK: stablehlo.concatenate {{.*}} -> tensor<2x4xf64>

// -----

// Unsigned ui8 indices with MSB set (127, 128) must be zero-extended and fuse
// cleanly into slice_sizes = [2, 1] when within bounds.
func.func @concat_gather_ui8_msb(%buf: tensor<200x4xf64>, %i: tensor<1x4x1xui8>) -> tensor<2x4xf64> {
  %c127 = stablehlo.constant dense<127> : tensor<1x4x1xui8>
  %c128 = stablehlo.constant dense<128> : tensor<1x4x1xui8>
  %idx0 = stablehlo.concatenate %c127, %i, dim = 2 : (tensor<1x4x1xui8>, tensor<1x4x1xui8>) -> tensor<1x4x2xui8>
  %idx1 = stablehlo.concatenate %c128, %i, dim = 2 : (tensor<1x4x1xui8>, tensor<1x4x1xui8>) -> tensor<1x4x2xui8>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<200x4xf64>, tensor<1x4x2xui8>) -> tensor<1x4xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<200x4xf64>, tensor<1x4x2xui8>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %g0, %g1, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>
  return %res : tensor<2x4xf64>
}

// CHECK-LABEL: func.func @concat_gather_ui8_msb
// CHECK: "stablehlo.gather"
// CHECK-SAME: offset_dims = [0]
// CHECK-SAME: collapsed_slice_dims = [1]
// CHECK-SAME: start_index_map = [0, 1]
// CHECK-SAME: slice_sizes = array<i64: 2, 1>
// CHECK-NOT: stablehlo.gather

// -----

// Indices built via stablehlo.pad along index_vector_dim (as produced after
// canonicalizing concatenate(const, dynamic_indices)) fuse into one gather.
func.func @concat_gather_padded_indices(%src: tensor<3x30x40xf64>, %dyn: tensor<1x22x54x2xi64>) -> tensor<3x22x54xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %i0 = stablehlo.pad %dyn, %c0, low = [0, 0, 0, 1], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x22x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %i1 = stablehlo.pad %dyn, %c1, low = [0, 0, 0, 1], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x22x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %i2 = stablehlo.pad %dyn, %c2, low = [0, 0, 0, 1], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x22x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %g0 = "stablehlo.gather"(%src, %i0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g1 = "stablehlo.gather"(%src, %i1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %g2 = "stablehlo.gather"(%src, %i2) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %out = stablehlo.concatenate %g0, %g1, %g2, dim = 0 : (tensor<1x22x54xf64>, tensor<1x22x54xf64>, tensor<1x22x54xf64>) -> tensor<3x22x54xf64>
  return %out : tensor<3x22x54xf64>
}

// CHECK-LABEL: func.func @concat_gather_padded_indices
// CHECK-SAME: (%[[SRC:.*]]: tensor<3x30x40xf64>, %[[DYN:.*]]: tensor<1x22x54x2xi64>)
// CHECK-NOT: stablehlo.concatenate
// CHECK: %[[IDX:.*]] = stablehlo.reshape %[[DYN]] : (tensor<1x22x54x2xi64>) -> tensor<22x54x2xi64>
// CHECK: %[[G:.*]] = "stablehlo.gather"(%[[SRC]], %[[IDX]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1, 2], start_index_map = [1, 2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 3, 1, 1>}> : (tensor<3x30x40xf64>, tensor<22x54x2xi64>) -> tensor<3x22x54xf64>
// CHECK-NEXT: return %[[G]]

// TD-LABEL: func.func @concat_gather_padded_indices
// TD-SAME: (%[[SRC:.*]]: tensor<3x30x40xf64>, %[[DYN:.*]]: tensor<1x22x54x2xi64>)
// TD-NOT: stablehlo.concatenate
// TD: "stablehlo.gather"(%[[SRC]], %{{.*}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1, 2], start_index_map = [1, 2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 3, 1, 1>}> : (tensor<3x30x40xf64>, tensor<22x54x2xi64>) -> tensor<3x22x54xf64>

// -----

sdy.mesh @mesh2 = <["x"=2]>

// Negative: sdy.sharding on an inner gather or wrapper reshape/broadcast must
// not be dropped by fusing.
func.func @concat_gather_inner_sharding_bails(%buf: tensor<4x10xf64>, %i: tensor<1x4x1xi64>, %i2: tensor<4x1xi64>) -> (tensor<2x4xf64>, tensor<4x2xf64>, tensor<4x2xf64>) {
  %c0 = stablehlo.constant dense<0> : tensor<1x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x4x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{}, {"x"}]>]>} : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %cat_g = stablehlo.concatenate %g0, %g1, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>

  %d0 = stablehlo.constant dense<0> : tensor<4x1xi64>
  %d1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %j0 = stablehlo.concatenate %d0, %i2, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %j1 = stablehlo.concatenate %d1, %i2, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %h0 = "stablehlo.gather"(%buf, %j0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %h1 = "stablehlo.gather"(%buf, %j1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %r0 = stablehlo.reshape %h0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh2, [{"x"}, {}]>]>} : (tensor<4xf64>) -> tensor<4x1xf64>
  %r1 = stablehlo.reshape %h1 : (tensor<4xf64>) -> tensor<4x1xf64>
  %cat_r = stablehlo.concatenate %r0, %r1, dim = 1 : (tensor<4x1xf64>, tensor<4x1xf64>) -> tensor<4x2xf64>

  %k0 = "stablehlo.gather"(%buf, %j0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %k1 = "stablehlo.gather"(%buf, %j1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<4x2xi64>) -> tensor<4xf64>
  %b0 = stablehlo.broadcast_in_dim %k0, dims = [0] {mhlo.sharding = "{replicated}"} : (tensor<4xf64>) -> tensor<4x1xf64>
  %b1 = stablehlo.broadcast_in_dim %k1, dims = [0] : (tensor<4xf64>) -> tensor<4x1xf64>
  %cat_b = stablehlo.concatenate %b0, %b1, dim = 1 : (tensor<4x1xf64>, tensor<4x1xf64>) -> tensor<4x2xf64>

  return %cat_g, %cat_r, %cat_b : tensor<2x4xf64>, tensor<4x2xf64>, tensor<4x2xf64>
}

// TD-LABEL: func.func @concat_gather_inner_sharding_bails
// TD: stablehlo.concatenate {{.*}} -> tensor<2x4xf64>
// TD: stablehlo.concatenate {{.*}} -> tensor<4x2xf64>
// TD: stablehlo.concatenate {{.*}} -> tensor<4x2xf64>

// -----

// Negative: offset_dims ordering prevents fusing operand dim 1 along concat
// dim 0 because operand dim 0 is already an uncollapsed offset dim at output
// axis 1 (uncollapsedBefore = 1 requires newOffsetDims[0] < concatDim = 0).
func.func @concat_gather_offset_order_bails(%buf: tensor<5x4x10xf64>, %i: tensor<1x6x1xi64>) -> tensor<2x5x6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<1x6x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<1x6x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x6x1xi64>, tensor<1x6x1xi64>) -> tensor<1x6x2xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 2 : (tensor<1x6x1xi64>, tensor<1x6x1xi64>) -> tensor<1x6x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [1, 2], start_index_map = [1, 2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1, 1>}> : (tensor<5x4x10xf64>, tensor<1x6x2xi64>) -> tensor<1x5x6xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [1, 2], start_index_map = [1, 2], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1, 1>}> : (tensor<5x4x10xf64>, tensor<1x6x2xi64>) -> tensor<1x5x6xf64>
  %res = stablehlo.concatenate %g0, %g1, dim = 0 : (tensor<1x5x6xf64>, tensor<1x5x6xf64>) -> tensor<2x5x6xf64>
  return %res : tensor<2x5x6xf64>
}

// TD-LABEL: func.func @concat_gather_offset_order_bails
// TD: "stablehlo.gather"
// TD: "stablehlo.gather"
// TD: stablehlo.concatenate {{.*}} -> tensor<2x5x6xf64>

// -----

// Negative: non-empty operand_batching_dims / start_indices_batching_dims must
// bail out.
func.func @concat_gather_batching_dims_bails(%buf: tensor<2x4x10xf64>, %i: tensor<2x1x6x1xi64>) -> tensor<2x2x6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<2x1x6x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<2x1x6x1xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 3 : (tensor<2x1x6x1xi64>, tensor<2x1x6x1xi64>) -> tensor<2x1x6x2xi64>
  %idx1 = stablehlo.concatenate %c1, %i, dim = 3 : (tensor<2x1x6x1xi64>, tensor<2x1x6x1xi64>) -> tensor<2x1x6x2xi64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1, 2], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<2x4x10xf64>, tensor<2x1x6x2xi64>) -> tensor<2x1x6xf64>
  %g1 = "stablehlo.gather"(%buf, %idx1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1, 2], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<2x4x10xf64>, tensor<2x1x6x2xi64>) -> tensor<2x1x6xf64>
  %res = stablehlo.concatenate %g0, %g1, dim = 1 : (tensor<2x1x6xf64>, tensor<2x1x6xf64>) -> tensor<2x2x6xf64>
  return %res : tensor<2x2x6xf64>
}

// TD-LABEL: func.func @concat_gather_batching_dims_bails
// TD: "stablehlo.gather"
// TD: "stablehlo.gather"
// TD: stablehlo.concatenate {{.*}} -> tensor<2x2x6xf64>

// -----

// Negative: negative constant start indices (-1, 0) rely on gather clamping
// (-1 -> 0) and must not fuse into a slice of length 2.
func.func @concat_gather_negative_start_bails(%buf: tensor<4x10xf64>, %i: tensor<1x4x1xi64>) -> tensor<2x4xf64> {
  %cm1 = stablehlo.constant dense<-1> : tensor<1x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<1x4x1xi64>
  %idxm1 = stablehlo.concatenate %cm1, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %idx0 = stablehlo.concatenate %c0, %i, dim = 2 : (tensor<1x4x1xi64>, tensor<1x4x1xi64>) -> tensor<1x4x2xi64>
  %gm1 = "stablehlo.gather"(%buf, %idxm1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %g0 = "stablehlo.gather"(%buf, %idx0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<4x10xf64>, tensor<1x4x2xi64>) -> tensor<1x4xf64>
  %res = stablehlo.concatenate %gm1, %g0, dim = 0 : (tensor<1x4xf64>, tensor<1x4xf64>) -> tensor<2x4xf64>
  return %res : tensor<2x4xf64>
}

// TD-LABEL: func.func @concat_gather_negative_start_bails
// TD: "stablehlo.gather"
// TD: "stablehlo.gather"
// TD: stablehlo.concatenate {{.*}} -> tensor<2x4xf64>

// -----

// Negative: stablehlo.pad with non-zero interior padding or padding along a
// non-index_vector_dim axis must bail out.
func.func @concat_gather_bad_pad_bails(%src: tensor<3x30x40xf64>, %dyn1: tensor<1x22x54x2xi64>, %dyn2: tensor<1x21x54x2xi64>) -> (tensor<2x22x54xf64>, tensor<2x22x54xf64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>

  // Non-zero interior padding along index_vector_dim.
  %pi0 = stablehlo.pad %dyn1, %c0, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 1] : (tensor<1x22x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %pi1 = stablehlo.pad %dyn1, %c1, low = [0, 0, 0, 0], high = [0, 0, 0, 0], interior = [0, 0, 0, 1] : (tensor<1x22x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %gi0 = "stablehlo.gather"(%src, %pi0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %gi1 = "stablehlo.gather"(%src, %pi1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %out_int = stablehlo.concatenate %gi0, %gi1, dim = 0 : (tensor<1x22x54xf64>, tensor<1x22x54xf64>) -> tensor<2x22x54xf64>

  // Edge padding along non-index_vector_dim axis (axis 1).
  %pa0 = stablehlo.pad %dyn2, %c0, low = [0, 1, 0, 1], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x21x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %pa1 = stablehlo.pad %dyn2, %c1, low = [0, 1, 0, 1], high = [0, 0, 0, 0], interior = [0, 0, 0, 0] : (tensor<1x21x54x2xi64>, tensor<i64>) -> tensor<1x22x54x3xi64>
  %ga0 = "stablehlo.gather"(%src, %pa0) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %ga1 = "stablehlo.gather"(%src, %pa1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x30x40xf64>, tensor<1x22x54x3xi64>) -> tensor<1x22x54xf64>
  %out_axis = stablehlo.concatenate %ga0, %ga1, dim = 0 : (tensor<1x22x54xf64>, tensor<1x22x54xf64>) -> tensor<2x22x54xf64>

  return %out_int, %out_axis : tensor<2x22x54xf64>, tensor<2x22x54xf64>
}

// TD-LABEL: func.func @concat_gather_bad_pad_bails
// TD: "stablehlo.gather"
// TD: "stablehlo.gather"
// TD: stablehlo.concatenate {{.*}} -> tensor<2x22x54xf64>
// TD: "stablehlo.gather"
// TD: "stablehlo.gather"
// TD: stablehlo.concatenate {{.*}} -> tensor<2x22x54xf64>
