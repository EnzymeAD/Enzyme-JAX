// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Inserting unit dimensions moves the varying axis from 0 to 1. Each row
// gathers one value, repeated three times: [[1, 1, 1], [3, 3, 3]].
// The add after the reshape keeps it inside the index expression.
func.func @insert_unit_dims(%input: tensor<8xi64>) -> tensor<1x2x3xi64> {
  %two = stablehlo.constant dense<2> : tensor<2x3xi64>
  %one = stablehlo.constant dense<1> : tensor<1x2x1x3xi64>
  %i = stablehlo.iota dim = 0 : tensor<2x3xi64>
  %scaled = stablehlo.multiply %i, %two : tensor<2x3xi64>
  %view = stablehlo.reshape %scaled : (tensor<2x3xi64>) -> tensor<1x2x1x3xi64>
  %indices = stablehlo.add %view, %one : tensor<1x2x1x3xi64>
  %gather = "stablehlo.gather"(%input, %indices) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
    indices_are_sorted = false, slice_sizes = array<i64: 1>
  }> : (tensor<8xi64>, tensor<1x2x1x3xi64>) -> tensor<1x2x3xi64>
  return %gather : tensor<1x2x3xi64>
}
// CHECK-LABEL: @insert_unit_dims
// CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %arg0 [1:5:2] : (tensor<8xi64>) -> tensor<2xi64>
// CHECK-NEXT: %[[BROADCAST:.*]] = stablehlo.broadcast_in_dim %[[SLICE]], dims = [1] : (tensor<2xi64>) -> tensor<1x2x3xi64>
// CHECK-NEXT: return %[[BROADCAST]]

// The non-varying 3x4 dimensions can merge into 12. The varying axis still
// has extent 2 and stride 12, so rows gather 1 and 3 respectively.
func.func @regroup_nonvarying_dims(%input: tensor<8xi64>) -> tensor<2x12xi64> {
  %two = stablehlo.constant dense<2> : tensor<2x3x4xi64>
  %one = stablehlo.constant dense<1> : tensor<2x12x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<2x3x4xi64>
  %scaled = stablehlo.multiply %i, %two : tensor<2x3x4xi64>
  %view = stablehlo.reshape %scaled : (tensor<2x3x4xi64>) -> tensor<2x12x1xi64>
  %indices = stablehlo.add %view, %one : tensor<2x12x1xi64>
  %gather = "stablehlo.gather"(%input, %indices) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
    indices_are_sorted = false, slice_sizes = array<i64: 1>
  }> : (tensor<8xi64>, tensor<2x12x1xi64>) -> tensor<2x12xi64>
  return %gather : tensor<2x12xi64>
}
// CHECK-LABEL: @regroup_nonvarying_dims
// CHECK-NEXT: %[[SLICE:.*]] = stablehlo.slice %arg0 [1:5:2] : (tensor<8xi64>) -> tensor<2xi64>
// CHECK-NEXT: %[[BROADCAST:.*]] = stablehlo.broadcast_in_dim %[[SLICE]], dims = [0] : (tensor<2xi64>) -> tensor<2x12xi64>
// CHECK-NEXT: return %[[BROADCAST]]

// Equal extents are insufficient: input dimension 1 has stride 3, while
// output dimensions 1 and 2 have strides 2 and 1. Neither is the same iota.
// The result is [[[1,1],[1,3]], [[3,3],[1,1]], [[1,3],[3,3]]].
func.func @changed_stride(%input: tensor<8xi64>) -> tensor<3x2x2xi64> {
  %two = stablehlo.constant dense<2> : tensor<2x2x3xi64>
  %one = stablehlo.constant dense<1> : tensor<3x2x2x1xi64>
  %i = stablehlo.iota dim = 1 : tensor<2x2x3xi64>
  %scaled = stablehlo.multiply %i, %two : tensor<2x2x3xi64>
  %view = stablehlo.reshape %scaled : (tensor<2x2x3xi64>) -> tensor<3x2x2x1xi64>
  %indices = stablehlo.add %view, %one : tensor<3x2x2x1xi64>
  %gather = "stablehlo.gather"(%input, %indices) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>,
    indices_are_sorted = false, slice_sizes = array<i64: 1>
  }> : (tensor<8xi64>, tensor<3x2x2x1xi64>) -> tensor<3x2x2xi64>
  return %gather : tensor<3x2x2xi64>
}
// CHECK-LABEL: @changed_stride
// CHECK: %[[GATHER:.*]] = "stablehlo.gather"
// CHECK-NEXT: return %[[GATHER]]

// Splitting the varying axis 6 into 2x3 produces two varying dimensions,
// which cannot be represented by a single IotaLikeTensor; the index is small
// enough to be read from its values instead: the odd elements of the first
// twelve.
func.func @split_varying_dim(%input: tensor<16xi64>) -> tensor<2x3xi64> {
  %two = stablehlo.constant dense<2> : tensor<6xi64>
  %one = stablehlo.constant dense<1> : tensor<2x3x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<6xi64>
  %scaled = stablehlo.multiply %i, %two : tensor<6xi64>
  %view = stablehlo.reshape %scaled : (tensor<6xi64>) -> tensor<2x3x1xi64>
  %indices = stablehlo.add %view, %one : tensor<2x3x1xi64>
  %gather = "stablehlo.gather"(%input, %indices) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>,
    indices_are_sorted = false, slice_sizes = array<i64: 1>
  }> : (tensor<16xi64>, tensor<2x3x1xi64>) -> tensor<2x3xi64>
  return %gather : tensor<2x3xi64>
}
// CHECK-LABEL: @split_varying_dim
// CHECK-NEXT: %[[HEAD:.*]] = stablehlo.slice %arg0 [0:12] : (tensor<16xi64>) -> tensor<12xi64>
// CHECK-NEXT: %[[PAIRS:.*]] = stablehlo.reshape %[[HEAD]] : (tensor<12xi64>) -> tensor<2x3x2xi64>
// CHECK-NEXT: %[[ODD:.*]] = stablehlo.slice %[[PAIRS]] [0:2, 0:3, 1:2] : (tensor<2x3x2xi64>) -> tensor<2x3x1xi64>
// CHECK-NEXT: %[[RESULT:.*]] = stablehlo.reshape %[[ODD]] : (tensor<2x3x1xi64>) -> tensor<2x3xi64>
// CHECK-NEXT: return %[[RESULT]]

// Regrouping purely broadcast dimensions collapses reshape(broadcast_in_dim)
// into broadcast_in_dim for non-constant inputs.
func.func @reshape_broadcast_regroup_non_constant(%x: tensor<3xi64>) -> tensor<3x4x6xi64> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<3xi64>) -> tensor<3x2x2x2x3xi64>
  %r = stablehlo.reshape %b : (tensor<3x2x2x2x3xi64>) -> tensor<3x4x6xi64>
  return %r : tensor<3x4x6xi64>
}
// CHECK-LABEL: @reshape_broadcast_regroup_non_constant
// CHECK-SAME: (%[[X:.+]]: tensor<3xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0] : (tensor<3xi64>) -> tensor<3x4x6xi64>
// CHECK-NEXT: return %[[B]]

// Negative test: a reshape that merges a varying broadcast dimension must stay.
func.func @reshape_broadcast_varying_merged_kept(%x: tensor<3x2xi64>) -> tensor<3x4xi64> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<3x2xi64>) -> tensor<3x2x2xi64>
  %r = stablehlo.reshape %b : (tensor<3x2x2xi64>) -> tensor<3x4xi64>
  return %r : tensor<3x4xi64>
}
// CHECK-LABEL: @reshape_broadcast_varying_merged_kept
// CHECK: stablehlo.reshape

// Invariant-dim constant reduction drops invariant constant axes that get
// merged by the reshape.
func.func @reshape_broadcast_invariant_const_reduced() -> tensor<4x4xi64> {
  %c = stablehlo.constant dense<[[10, 10], [10, 10], [20, 20], [35, 35]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x2xi64>
  %r = stablehlo.reshape %b : (tensor<4x2x2xi64>) -> tensor<4x4xi64>
  return %r : tensor<4x4xi64>
}
// CHECK-LABEL: @reshape_broadcast_invariant_const_reduced
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] : (tensor<4xi64>) -> tensor<4x4xi64>
// CHECK-NEXT: return %[[B]]

// Negative test: constant whose merged dimension varies must not be reduced.
func.func @reshape_broadcast_varying_const_merged_kept() -> tensor<4x4xi64> {
  %c = stablehlo.constant dense<[[10, 11], [20, 21], [30, 31], [40, 41]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x2xi64>
  %r = stablehlo.reshape %b : (tensor<4x2x2xi64>) -> tensor<4x4xi64>
  return %r : tensor<4x4xi64>
}
// CHECK-LABEL: @reshape_broadcast_varying_const_merged_kept
// CHECK: stablehlo.reshape

// Unit-dim assignment preserves monotonic broadcast_dimensions so inserting a
// leading unit dim folds cleanly into a reshape (dims = [1, 2]).
func.func @reshape_broadcast_unit_dim_monotonic(%x: tensor<3x1xi64>) -> tensor<1x3x1x1xi64> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<3x1xi64>) -> tensor<3x1x1xi64>
  %r = stablehlo.reshape %b : (tensor<3x1x1xi64>) -> tensor<1x3x1x1xi64>
  return %r : tensor<1x3x1x1xi64>
}
// CHECK-LABEL: @reshape_broadcast_unit_dim_monotonic
// CHECK-SAME: (%[[X:.+]]: tensor<3x1xi64>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<3x1xi64>) -> tensor<1x3x1x1xi64>
// CHECK-NEXT: return %[[R]]

// Unit-dim assignment keeps broadcast_dimensions monotonic when regrouping
// non-unit broadcast dims alongside a leading merged broadcast dim.
func.func @reshape_broadcast_unit_dim_regroup_monotonic(%x: tensor<3x1xi64>) -> tensor<4x3x2xi64> {
  %b = stablehlo.broadcast_in_dim %x, dims = [2, 3] : (tensor<3x1xi64>) -> tensor<2x2x3x2xi64>
  %r = stablehlo.reshape %b : (tensor<2x2x3x2xi64>) -> tensor<4x3x2xi64>
  return %r : tensor<4x3x2xi64>
}
// CHECK-LABEL: @reshape_broadcast_unit_dim_regroup_monotonic
// CHECK-SAME: (%[[X:.+]]: tensor<3x1xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 2] : (tensor<3x1xi64>) -> tensor<4x3x2xi64>
// CHECK-NEXT: return %[[B]]

// End-to-end tiled 3D clamped gather with folded 2D constant tables, tiled
// multi-axis reshape, invariant-dim constant broadcast, and Euclidean div/rem.
func.func @gather_tiled_folded_clamped(%input: tensor<6x6x6xi64>) -> tensor<4x4x4xi64> {
  // Clamped z-index = 36 * [1, 1, 2, 3], stored as a 4x2 constant invariant along dim 1.
  %cz = stablehlo.constant dense<[[36, 36], [36, 36], [72, 72], [108, 108]]> : tensor<4x2xi64>
  %zb = stablehlo.broadcast_in_dim %cz, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x2x2x2x1xi64>
  %zr = stablehlo.reshape %zb : (tensor<4x2x2x2x2x1xi64>) -> tensor<4x4x4x1xi64>

  // Tiled (y, x) = 6 * (1 + (2*j0 + j1)) + (1 + (2*i0 + i1)) with folded 2D tables.
  %cy = stablehlo.constant dense<[[6, 12], [18, 24]]> : tensor<2x2xi64>
  %cx = stablehlo.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi64>
  %c_pos = stablehlo.constant dense<[[0, 2], [4, 6], [8, 10], [12, 14]]> : tensor<4x2xi64>
  %c_neg = stablehlo.constant dense<[[0, -2], [-4, -6], [-8, -10], [-12, -14]]> : tensor<4x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x2x2x2xi64>

  %pos3 = stablehlo.broadcast_in_dim %c_pos, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x2xi64>
  %i0 = stablehlo.iota dim = 2 : tensor<4x2x2xi64>
  %t0 = stablehlo.add %pos3, %i0 : tensor<4x2x2xi64>
  %t0b = stablehlo.broadcast_in_dim %t0, dims = [0, 1, 3] : (tensor<4x2x2xi64>) -> tensor<4x2x2x2xi64>
  %j1 = stablehlo.iota dim = 2 : tensor<4x2x2x2xi64>
  %t1 = stablehlo.subtract %t0b, %j1 : tensor<4x2x2x2xi64>
  %neg4 = stablehlo.broadcast_in_dim %c_neg, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x2x2xi64>
  %t2 = stablehlo.add %neg4, %t1 : tensor<4x2x2x2xi64>
  %t3 = stablehlo.multiply %t2, %c2 : tensor<4x2x2x2xi64>
  %t3b = stablehlo.broadcast_in_dim %t3, dims = [0, 1, 2, 3] : (tensor<4x2x2x2xi64>) -> tensor<4x2x2x2x2x1xi64>
  %xb = stablehlo.broadcast_in_dim %cx, dims = [2, 4] : (tensor<2x2xi64>) -> tensor<4x2x2x2x2x1xi64>
  %t4 = stablehlo.add %xb, %t3b : tensor<4x2x2x2x2x1xi64>
  %yb = stablehlo.broadcast_in_dim %cy, dims = [1, 2] : (tensor<2x2xi64>) -> tensor<4x2x2x2x2x1xi64>
  %yx = stablehlo.add %yb, %t4 : tensor<4x2x2x2x2x1xi64>
  %yxr = stablehlo.reshape %yx : (tensor<4x2x2x2x2x1xi64>) -> tensor<4x4x4x1xi64>

  %lin = stablehlo.add %zr, %yxr : tensor<4x4x4x1xi64>
  %c36 = stablehlo.constant dense<36> : tensor<4x4x4x1xi64>
  %c6 = stablehlo.constant dense<6> : tensor<4x4x4x1xi64>
  %d0 = stablehlo.divide %lin, %c36 : tensor<4x4x4x1xi64>
  %q1 = stablehlo.divide %lin, %c6 : tensor<4x4x4x1xi64>
  %d1 = stablehlo.remainder %q1, %c6 : tensor<4x4x4x1xi64>
  %d2 = stablehlo.remainder %lin, %c6 : tensor<4x4x4x1xi64>
  %idx = stablehlo.concatenate %d0, %d1, %d2, dim = 3 : (tensor<4x4x4x1xi64>, tensor<4x4x4x1xi64>, tensor<4x4x4x1xi64>) -> tensor<4x4x4x3xi64>
  %gather = "stablehlo.gather"(%input, %idx) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>,
    indices_are_sorted = false, slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<6x6x6xi64>, tensor<4x4x4x3xi64>) -> tensor<4x4x4xi64>
  return %gather : tensor<4x4x4xi64>
}
// CHECK-LABEL: @gather_tiled_folded_clamped
// CHECK-SAME: (%[[IN:.+]]: tensor<6x6x6xi64>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %[[IN]]
// CHECK-NOT: stablehlo.gather
// CHECK: %[[OUT:.+]] = stablehlo.concatenate
// CHECK-NOT: stablehlo.gather
// CHECK: return %[[OUT]]

func.func @main() {
  %input = stablehlo.iota dim = 0 : tensor<8xi64>
  %insert = func.call @insert_unit_dims(%input) : (tensor<8xi64>) -> tensor<1x2x3xi64>
  %insert_expected = stablehlo.constant dense<[[[1, 1, 1], [3, 3, 3]]]> : tensor<1x2x3xi64>
  "check.expect_eq"(%insert, %insert_expected) : (tensor<1x2x3xi64>, tensor<1x2x3xi64>) -> ()
  %regroup = func.call @regroup_nonvarying_dims(%input) : (tensor<8xi64>) -> tensor<2x12xi64>
  %regroup_expected = stablehlo.constant dense<[[1,1,1,1,1,1,1,1,1,1,1,1], [3,3,3,3,3,3,3,3,3,3,3,3]]> : tensor<2x12xi64>
  "check.expect_eq"(%regroup, %regroup_expected) : (tensor<2x12xi64>, tensor<2x12xi64>) -> ()
  %changed = func.call @changed_stride(%input) : (tensor<8xi64>) -> tensor<3x2x2xi64>
  %changed_expected = stablehlo.constant dense<[[[1,1],[1,3]], [[3,3],[1,1]], [[1,3],[3,3]]]> : tensor<3x2x2xi64>
  "check.expect_eq"(%changed, %changed_expected) : (tensor<3x2x2xi64>, tensor<3x2x2xi64>) -> ()
  %input16 = stablehlo.iota dim = 0 : tensor<16xi64>
  %split = func.call @split_varying_dim(%input16) : (tensor<16xi64>) -> tensor<2x3xi64>
  %split_expected = stablehlo.constant dense<[[1,3,5], [7,9,11]]> : tensor<2x3xi64>
  "check.expect_eq"(%split, %split_expected) : (tensor<2x3xi64>, tensor<2x3xi64>) -> ()

  %x3 = stablehlo.constant dense<[10, 20, 30]> : tensor<3xi64>
  %rb_nc = func.call @reshape_broadcast_regroup_non_constant(%x3) : (tensor<3xi64>) -> tensor<3x4x6xi64>
  %rb_nc_exp = stablehlo.broadcast_in_dim %x3, dims = [0] : (tensor<3xi64>) -> tensor<3x4x6xi64>
  "check.expect_eq"(%rb_nc, %rb_nc_exp) : (tensor<3x4x6xi64>, tensor<3x4x6xi64>) -> ()

  %x32 = stablehlo.constant dense<[[1, 2], [3, 4], [5, 6]]> : tensor<3x2xi64>
  %rb_kept = func.call @reshape_broadcast_varying_merged_kept(%x32) : (tensor<3x2xi64>) -> tensor<3x4xi64>
  %rb_kept_exp = stablehlo.constant dense<[[1, 1, 2, 2], [3, 3, 4, 4], [5, 5, 6, 6]]> : tensor<3x4xi64>
  "check.expect_eq"(%rb_kept, %rb_kept_exp) : (tensor<3x4xi64>, tensor<3x4xi64>) -> ()

  %rb_inv = func.call @reshape_broadcast_invariant_const_reduced() : () -> tensor<4x4xi64>
  %rb_inv_1d = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
  %rb_inv_exp = stablehlo.broadcast_in_dim %rb_inv_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x4xi64>
  "check.expect_eq"(%rb_inv, %rb_inv_exp) : (tensor<4x4xi64>, tensor<4x4xi64>) -> ()

  %rb_vconst = func.call @reshape_broadcast_varying_const_merged_kept() : () -> tensor<4x4xi64>
  %rb_vconst_exp = stablehlo.constant dense<[[10, 10, 11, 11], [20, 20, 21, 21], [30, 30, 31, 31], [40, 40, 41, 41]]> : tensor<4x4xi64>
  "check.expect_eq"(%rb_vconst, %rb_vconst_exp) : (tensor<4x4xi64>, tensor<4x4xi64>) -> ()

  %x31 = stablehlo.constant dense<[[10], [20], [30]]> : tensor<3x1xi64>
  %rb_unit = func.call @reshape_broadcast_unit_dim_monotonic(%x31) : (tensor<3x1xi64>) -> tensor<1x3x1x1xi64>
  %rb_unit_exp = stablehlo.reshape %x31 : (tensor<3x1xi64>) -> tensor<1x3x1x1xi64>
  "check.expect_eq"(%rb_unit, %rb_unit_exp) : (tensor<1x3x1x1xi64>, tensor<1x3x1x1xi64>) -> ()

  %rb_unit_rg = func.call @reshape_broadcast_unit_dim_regroup_monotonic(%x31) : (tensor<3x1xi64>) -> tensor<4x3x2xi64>
  %rb_unit_rg_exp = stablehlo.broadcast_in_dim %x31, dims = [1, 2] : (tensor<3x1xi64>) -> tensor<4x3x2xi64>
  "check.expect_eq"(%rb_unit_rg, %rb_unit_rg_exp) : (tensor<4x3x2xi64>, tensor<4x3x2xi64>) -> ()

  %in6_flat = stablehlo.iota dim = 0 : tensor<216xi64>
  %in6 = stablehlo.reshape %in6_flat : (tensor<216xi64>) -> tensor<6x6x6xi64>
  %g_res = func.call @gather_tiled_folded_clamped(%in6) : (tensor<6x6x6xi64>) -> tensor<4x4x4xi64>
  %g_edge = stablehlo.slice %in6 [1:2, 1:5, 1:5] : (tensor<6x6x6xi64>) -> tensor<1x4x4xi64>
  %g_body = stablehlo.slice %in6 [1:4, 1:5, 1:5] : (tensor<6x6x6xi64>) -> tensor<3x4x4xi64>
  %g_exp = stablehlo.concatenate %g_edge, %g_body, dim = 0 : (tensor<1x4x4xi64>, tensor<3x4x4xi64>) -> tensor<4x4x4xi64>
  "check.expect_eq"(%g_res, %g_exp) : (tensor<4x4x4xi64>, tensor<4x4x4xi64>) -> ()
  return
}
