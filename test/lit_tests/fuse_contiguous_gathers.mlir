// RUN: enzymexlamlir-opt %s --auto-batching | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=fuse_contiguous_strided_gathers;small_batched_gather_to_select" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --auto-batching="gather_fusion_passes=false" | FileCheck %s --check-prefix=DISABLED
// RUN: enzymexlamlir-opt %s --auto-batching="max_small_array_gather_cols=2 max_row_gather_stride=2 max_row_gather_table_bytes=64" | FileCheck %s --check-prefix=CAPPED

// Contiguous strided 1D gathers (row * 2 + {0, 1}) fuse into a single 2D row
// gather followed by static column slices and per-element out-of-bounds
// clamping to table[0] / table[15].
func.func @fuse_strided_mul(%table: tensor<16xf64>, %row: tensor<8xi64>) -> tensor<8xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<8xi64>
  %c1 = stablehlo.constant dense<1> : tensor<8xi64>
  %base = stablehlo.multiply %row, %c2 : tensor<8xi64>
  %idx1 = stablehlo.add %base, %c1 : tensor<8xi64>
  %i0 = stablehlo.reshape %base : (tensor<8xi64>) -> tensor<8x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<8xi64>) -> tensor<8x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<8x1xi64>) -> tensor<8xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<8x1xi64>) -> tensor<8xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<8xf64>
  return %sum : tensor<8xf64>
}

// CHECK-LABEL: func.func @fuse_strided_mul(
// CHECK-SAME:    %[[TABLE:.+]]: tensor<16xf64>, %[[ROW:.+]]: tensor<8xi64>)
// CHECK-DAG:   stablehlo.slice %[[TABLE]] [0:1] : (tensor<16xf64>) -> tensor<1xf64>
// CHECK-DAG:   stablehlo.slice %[[TABLE]] [15:16] : (tensor<16xf64>) -> tensor<1xf64>
// CHECK-DAG:   %[[TABLE2D:.+]] = stablehlo.reshape %[[TABLE]] : (tensor<16xf64>) -> tensor<8x2xf64>
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<8x2xf64>, tensor<8x1xi64>) -> tensor<8x2xf64>
// CHECK:       stablehlo.compare LT, %[[ROW]], %{{.+}}, SIGNED : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK:       stablehlo.compare GE, %[[ROW]], %{{.+}}, SIGNED : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK:       stablehlo.select

// DISABLED-LABEL: func.func @fuse_strided_mul(
// DISABLED-NOT:   tensor<8x2xf64>
// DISABLED:       "stablehlo.gather"
// DISABLED:       "stablehlo.gather"

// CAPPED-LABEL: func.func @fuse_strided_mul(
// CAPPED-NOT:   tensor<8x2xf64>
// CAPPED:       "stablehlo.gather"
// CAPPED:       "stablehlo.gather"

// Shift-left stride with provably non-wrapping widening i32->i64 convert and
// non-zero row shift (offsets 4 and 5 with stride 4 -> rowShift = 1, cols 0
// and 1). Because row is iota [0, 3], row + 1 is provably in [1, 4] < 8, so
// no out-of-bounds clamping selects are emitted.
func.func @fuse_strided_shl_and_row_shift(%table: tensor<32xf64>) -> tensor<4x1xf64> {
  %row32 = stablehlo.iota dim = 0 : tensor<4xi32>
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %base32 = stablehlo.shift_left %row32, %c2 : tensor<4xi32>
  %base64 = stablehlo.convert %base32 : (tensor<4xi32>) -> tensor<4xi64>
  %idx0 = stablehlo.add %base64, %c4 : tensor<4xi64>
  %idx1 = stablehlo.add %base64, %c5 : tensor<4xi64>
  %i0 = stablehlo.reshape %idx0 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4x1xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4x1xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4x1xf64>
  return %sum : tensor<4x1xf64>
}

// CHECK-LABEL: func.func @fuse_strided_shl_and_row_shift(
// CHECK-SAME:    %[[TABLE:.+]]: tensor<32xf64>)
// CHECK:       %[[TABLE2D:.+]] = stablehlo.reshape %[[TABLE]] : (tensor<32xf64>) -> tensor<8x4xf64>
// CHECK:       %[[SUBSPAN:.+]] = stablehlo.slice %[[TABLE2D]] [0:8, 0:2] : (tensor<8x4xf64>) -> tensor<8x2xf64>
// CHECK:       %[[ROW64:.+]] = stablehlo.convert %{{.+}} : (tensor<4xi32>) -> tensor<4xi64>
// CHECK:       %[[SHIFTED:.+]] = stablehlo.add %[[ROW64]], %{{.+}} : tensor<4xi64>
// CHECK:       %[[G:.+]] = "stablehlo.gather"(%[[SUBSPAN]], %{{.+}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<8x2xf64>, tensor<4x1xi64>) -> tensor<4x2xf64>
// CHECK-NOT:   stablehlo.select
// CHECK:       stablehlo.slice %[[G]] [0:4, 0:1] : (tensor<4x2xf64>) -> tensor<4x1xf64>
// CHECK:       stablehlo.slice %[[G]] [0:4, 1:2] : (tensor<4x2xf64>) -> tensor<4x1xf64>

// CAPPED-LABEL: func.func @fuse_strided_shl_and_row_shift(
// CAPPED-NOT:   tensor<8x4xf64>

// Unbounded narrow i32 shift before widening convert may wrap in i32 and must
// not be hoisted across the convert.
func.func @fuse_strided_wrapping_convert_rejected(%table: tensor<32xf64>, %row32: tensor<4xi32>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %base32 = stablehlo.shift_left %row32, %c2 : tensor<4xi32>
  %base64 = stablehlo.convert %base32 : (tensor<4xi32>) -> tensor<4xi64>
  %idx0 = stablehlo.add %base64, %c4 : tensor<4xi64>
  %idx1 = stablehlo.add %base64, %c5 : tensor<4xi64>
  %i0 = stablehlo.reshape %idx0 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_wrapping_convert_rejected(
// CHECK-NOT:   tensor<8x4xf64>
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"

// Unsigned ui8 offsets with the top bit set (128, 129) must zero-extend to
// targetRowShift = +64 (not -64) and use UNSIGNED comparison for clamping.
func.func @fuse_strided_unsigned_high_bit(%table: tensor<256xf64>, %row: tensor<4xui8>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xui8>
  %c128 = stablehlo.constant dense<128> : tensor<4xui8>
  %c129 = stablehlo.constant dense<129> : tensor<4xui8>
  %base = stablehlo.multiply %row, %c2 : tensor<4xui8>
  %idx0 = stablehlo.add %base, %c128 : tensor<4xui8>
  %idx1 = stablehlo.add %base, %c129 : tensor<4xui8>
  %i0 = stablehlo.reshape %idx0 : (tensor<4xui8>) -> tensor<4x1xui8>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xui8>) -> tensor<4x1xui8>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<256xf64>, tensor<4x1xui8>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<256xf64>, tensor<4x1xui8>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_unsigned_high_bit(
// CHECK-DAG:   %[[SHIFT64:.+]] = stablehlo.constant dense<64> : tensor<4xui8>
// CHECK-DAG:   %[[TABLE2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<256xf64>) -> tensor<128x2xf64>
// CHECK:       %[[SHIFTED:.+]] = stablehlo.add %{{.+}}, %[[SHIFT64]] : tensor<4xui8>
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}})
// CHECK:       stablehlo.compare GE, %[[SHIFTED]], %{{.+}}, UNSIGNED : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>

// Negative row shift (offsets -2, -1 with stride 2 -> targetRowShift = -1).
func.func @fuse_strided_negative_row_shift(%table: tensor<16xf64>, %row: tensor<4xi64>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %cm2 = stablehlo.constant dense<-2> : tensor<4xi64>
  %cm1 = stablehlo.constant dense<-1> : tensor<4xi64>
  %base = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %idx0 = stablehlo.add %base, %cm2 : tensor<4xi64>
  %idx1 = stablehlo.add %base, %cm1 : tensor<4xi64>
  %i0 = stablehlo.reshape %idx0 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_negative_row_shift(
// CHECK:       %[[SHIFTM1:.+]] = stablehlo.constant dense<-1> : tensor<4xi64>
// CHECK:       stablehlo.add %{{.+}}, %[[SHIFTM1]] : tensor<4xi64>
// CHECK:       "stablehlo.gather"

// Loop-invariant table reshape is hoisted out of stablehlo.while.
func.func @fuse_strided_loop_invariant_hoist(%table: tensor<16xf64>, %row: tensor<4xi64>, %n: tensor<i64>) -> tensor<4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %zero = stablehlo.constant dense<0.0> : tensor<4xf64>
  %c2v = stablehlo.constant dense<2> : tensor<4xi64>
  %c1v = stablehlo.constant dense<1> : tensor<4xi64>
  %r:3 = stablehlo.while(%k = %c0, %acc = %zero, %t = %table) : tensor<i64>, tensor<4xf64>, tensor<16xf64>
   cond {
    %c = stablehlo.compare LT, %k, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %base = stablehlo.multiply %row, %c2v : tensor<4xi64>
    %idx1 = stablehlo.add %base, %c1v : tensor<4xi64>
    %i0 = stablehlo.reshape %base : (tensor<4xi64>) -> tensor<4x1xi64>
    %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
    %g0 = "stablehlo.gather"(%t, %i0) <{
      dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false,
      slice_sizes = array<i64: 1>
    }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
    %g1 = "stablehlo.gather"(%t, %i1) <{
      dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
      indices_are_sorted = false,
      slice_sizes = array<i64: 1>
    }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
    %s = stablehlo.add %g0, %g1 : tensor<4xf64>
    %acc2 = stablehlo.add %acc, %s : tensor<4xf64>
    %kn = stablehlo.add %k, %c1 : tensor<i64>
    stablehlo.return %kn, %acc2, %t : tensor<i64>, tensor<4xf64>, tensor<16xf64>
  }
  return %r#1 : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_loop_invariant_hoist(
// CHECK-SAME:    %[[TABLE:.+]]: tensor<16xf64>
// CHECK:       %[[TABLE2D:.+]] = stablehlo.reshape %[[TABLE]] : (tensor<16xf64>) -> tensor<8x2xf64>
// CHECK:       stablehlo.while
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}})

// Duplicate gathers of the same offset and sparse gathers (2 of 8 cols) are
// not widened into a full-row gather.
func.func @fuse_strided_duplicate_and_sparse_not_fused(%table: tensor<32xf64>, %row: tensor<4xi64>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %base2 = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %i0 = stablehlo.reshape %base2 : (tensor<4xi64>) -> tensor<4x1xi64>
  %d0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %d1 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %base8 = stablehlo.multiply %row, %c8 : tensor<4xi64>
  %idx3 = stablehlo.add %base8, %c3 : tensor<4xi64>
  %j0 = stablehlo.reshape %base8 : (tensor<4xi64>) -> tensor<4x1xi64>
  %j3 = stablehlo.reshape %idx3 : (tensor<4xi64>) -> tensor<4x1xi64>
  %s0 = "stablehlo.gather"(%table, %j0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %s3 = "stablehlo.gather"(%table, %j3) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum0 = stablehlo.add %d0, %d1 : tensor<4xf64>
  %sum1 = stablehlo.add %s0, %s3 : tensor<4xf64>
  %sum = stablehlo.add %sum0, %sum1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_duplicate_and_sparse_not_fused(
// CHECK-NOT:   tensor<16x2xf64>
// CHECK-NOT:   tensor<4x8xf64>

// Table size not divisible by stride is not fused.
func.func @fuse_strided_non_divisible_not_fused(%table: tensor<15xf64>, %row: tensor<4xi64>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %base = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %idx1 = stablehlo.add %base, %c1 : tensor<4xi64>
  %i0 = stablehlo.reshape %base : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<15xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<15xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_non_divisible_not_fused(
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"

// Small batched 2D gather with strided index (row * 2 + 1): clamps negative
// row indices to column 0 (via LT 0) and over-bounds rows to column 3.
func.func @small_batched_gather_strided(%vals: tensor<8x4xf64>, %row: tensor<8xi64>) -> tensor<8x1xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<8xi64>
  %c1 = stablehlo.constant dense<1> : tensor<8xi64>
  %scaled = stablehlo.multiply %row, %c2 : tensor<8xi64>
  %idx = stablehlo.add %scaled, %c1 : tensor<8xi64>
  %i = stablehlo.reshape %idx : (tensor<8xi64>) -> tensor<8x1xi64>
  %g = "stablehlo.gather"(%vals, %i) <{
    dimension_numbers = #stablehlo.gather<offset_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<8x4xf64>, tensor<8x1xi64>) -> tensor<8x1xf64>
  return %g : tensor<8x1xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_strided(
// CHECK-NOT:   stablehlo.gather
// CHECK-DAG:   %[[C0:.+]] = stablehlo.slice %{{.+}} [0:8, 0:1] : (tensor<8x4xf64>) -> tensor<8x1xf64>
// CHECK-DAG:   %[[C1:.+]] = stablehlo.slice %{{.+}} [0:8, 1:2] : (tensor<8x4xf64>) -> tensor<8x1xf64>
// CHECK-DAG:   %[[C3:.+]] = stablehlo.slice %{{.+}} [0:8, 3:4] : (tensor<8x4xf64>) -> tensor<8x1xf64>
// CHECK:       stablehlo.compare EQ, %{{.+}}, %{{.+}}, SIGNED : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK:       %[[SEL0:.+]] = stablehlo.select %{{.+}}, %[[C1]], %[[C3]] : tensor<8x1xi1>, tensor<8x1xf64>
// CHECK:       stablehlo.compare LT, %{{.+}}, %{{.+}}, SIGNED : (tensor<8xi64>, tensor<8xi64>) -> tensor<8xi1>
// CHECK:       stablehlo.select %{{.+}}, %[[C0]], %[[SEL0]] : tensor<8x1xi1>, tensor<8x1xf64>

// CAPPED-LABEL: func.func @small_batched_gather_strided(
// CAPPED:       "stablehlo.gather"

// Unstrided small batched 2D gather with collapsed rank-1 output, multi-step
// EQ/LE select chain (numChoices = 3), and loop-invariant slice hoisting.
func.func @small_batched_gather_unstrided_collapsed_and_hoisted(%vals: tensor<4x3xf64>, %idx: tensor<4xi64>, %n: tensor<i64>) -> tensor<4xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c1v = stablehlo.constant dense<1> : tensor<4xi64>
  %zero = stablehlo.constant dense<0.0> : tensor<4xf64>
  %r:3 = stablehlo.while(%k = %c0, %acc = %zero, %v = %vals) : tensor<i64>, tensor<4xf64>, tensor<4x3xf64>
   cond {
    %c = stablehlo.compare LT, %k, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %shifted = stablehlo.add %idx, %c1v : tensor<4xi64>
    %i = stablehlo.reshape %shifted : (tensor<4xi64>) -> tensor<4x1xi64>
    %g = "stablehlo.gather"(%v, %i) <{
      dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
      indices_are_sorted = false,
      slice_sizes = array<i64: 1, 1>
    }> : (tensor<4x3xf64>, tensor<4x1xi64>) -> tensor<4xf64>
    %acc2 = stablehlo.add %acc, %g : tensor<4xf64>
    %kn = stablehlo.add %k, %c1 : tensor<i64>
    stablehlo.return %kn, %acc2, %v : tensor<i64>, tensor<4xf64>, tensor<4x3xf64>
  }
  return %r#1 : tensor<4xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_unstrided_collapsed_and_hoisted(
// CHECK-SAME:    %[[VALS:.+]]: tensor<4x3xf64>
// CHECK-DAG:   stablehlo.slice %[[VALS]] [0:4, 0:1] : (tensor<4x3xf64>) -> tensor<4x1xf64>
// CHECK-DAG:   stablehlo.slice %[[VALS]] [0:4, 1:2] : (tensor<4x3xf64>) -> tensor<4x1xf64>
// CHECK-DAG:   stablehlo.slice %[[VALS]] [0:4, 2:3] : (tensor<4x3xf64>) -> tensor<4x1xf64>
// CHECK:       stablehlo.while
// CHECK-NOT:   stablehlo.gather
// CHECK:       stablehlo.compare EQ, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<4xi1>, tensor<4xf64>
// CHECK:       stablehlo.compare LE, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<4xi1>, tensor<4xf64>

// Single-column small batched 2D gather lowers directly to a static slice.
func.func @small_batched_gather_single_col(%vals: tensor<4x1xf64>, %idx: tensor<4xi64>) -> tensor<4xf64> {
  %i = stablehlo.reshape %idx : (tensor<4xi64>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%vals, %i) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x1xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_single_col(
// CHECK-NOT:   stablehlo.gather
// CHECK-NOT:   stablehlo.compare
// CHECK-NOT:   stablehlo.select
// CHECK:       %[[S:.+]] = stablehlo.slice %{{.+}} [0:4, 0:1] : (tensor<4x1xf64>) -> tensor<4x1xf64>
// CHECK:       %[[R:.+]] = stablehlo.reshape %[[S]] : (tensor<4x1xf64>) -> tensor<4xf64>
// CHECK:       return %[[R]] : tensor<4xf64>

// Single strided gather is not fused.
func.func @single_gather_not_fused(%table: tensor<16xf64>, %row: tensor<8xi64>) -> tensor<8xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<8xi64>
  %base = stablehlo.multiply %row, %c2 : tensor<8xi64>
  %i0 = stablehlo.reshape %base : (tensor<8xi64>) -> tensor<8x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<8x1xi64>) -> tensor<8xf64>
  return %g0 : tensor<8xf64>
}

// CHECK-LABEL: func.func @single_gather_not_fused(
// CHECK:       "stablehlo.gather"(%{{.+}}, %{{.+}}) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<16xf64>, tensor<8x1xi64>) -> tensor<8xf64>

// Rank-2 clamped contiguous sub-span (cols 1 and 2 of stride 4): slices the
// reshaped table to [1:3], broadcasts the rank-1 clamp masks to rank-2,
// hoists one shared scalar broadcast per boundary, and clamps both low and
// high out-of-bounds lanes.
func.func @fuse_strided_rank2_clamped_subspan(%table: tensor<32xf64>, %row: tensor<4xi64>) -> tensor<4x1xf64> {
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %base = stablehlo.multiply %row, %c4 : tensor<4xi64>
  %idx1 = stablehlo.add %base, %c1 : tensor<4xi64>
  %idx2 = stablehlo.add %base, %c2 : tensor<4xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i2 = stablehlo.reshape %idx2 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4x1xf64>
  %g2 = "stablehlo.gather"(%table, %i2) <{
    dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4x1xf64>
  %sum = stablehlo.add %g1, %g2 : tensor<4x1xf64>
  return %sum : tensor<4x1xf64>
}

// CHECK-LABEL: func.func @fuse_strided_rank2_clamped_subspan(
// CHECK-SAME:    %[[TABLE:.+]]: tensor<32xf64>, %[[ROW:.+]]: tensor<4xi64>)
// CHECK-DAG:   %[[TABLE2D:.+]] = stablehlo.reshape %[[TABLE]] : (tensor<32xf64>) -> tensor<8x4xf64>
// CHECK-DAG:   %[[SUB:.+]] = stablehlo.slice %[[TABLE2D]] [0:8, 1:3] : (tensor<8x4xf64>) -> tensor<8x2xf64>
// CHECK:       "stablehlo.gather"(%[[SUB]], %{{.+}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> : (tensor<8x2xf64>, tensor<4x1xi64>) -> tensor<4x2xf64>
// CHECK:       %[[LT:.+]] = stablehlo.compare LT, %[[ROW]], %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       %[[GE:.+]] = stablehlo.compare GE, %[[ROW]], %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK-DAG:   stablehlo.broadcast_in_dim %[[LT]], dims = [0] : (tensor<4xi1>) -> tensor<4x1xi1>
// CHECK-DAG:   stablehlo.broadcast_in_dim %[[GE]], dims = [0] : (tensor<4xi1>) -> tensor<4x1xi1>
// CHECK:       stablehlo.select

// Mixed index widths (i32 and widened i64) sharing a narrow base must not
// bucket together into an invalid reshape.
func.func @fuse_strided_mixed_index_widths(%table: tensor<16xf64>) -> tensor<4xf64> {
  %row32 = stablehlo.iota dim = 0 : tensor<4xi32>
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %c1 = stablehlo.constant dense<1> : tensor<4xi32>
  %base32 = stablehlo.multiply %row32, %c2 : tensor<4xi32>
  %idx1_32 = stablehlo.add %base32, %c1 : tensor<4xi32>
  %idx1_64 = stablehlo.convert %idx1_32 : (tensor<4xi32>) -> tensor<4xi64>
  %i0 = stablehlo.reshape %base32 : (tensor<4xi32>) -> tensor<4x1xi32>
  %i1 = stablehlo.reshape %idx1_64 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi32>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_mixed_index_widths(
// CHECK-NOT:   tensor<8x2xf64>
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"

// Provably non-wrapping narrow i32 add before widening convert to i64 is
// crossed in extractBaseAndConstOffset and fuses.
func.func @fuse_strided_narrow_add_widening_ok(%table: tensor<16xf64>) -> tensor<4xf64> {
  %row32 = stablehlo.iota dim = 0 : tensor<4xi32>
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %c1 = stablehlo.constant dense<1> : tensor<4xi32>
  %base32 = stablehlo.multiply %row32, %c2 : tensor<4xi32>
  %idx1_32 = stablehlo.add %base32, %c1 : tensor<4xi32>
  %base64 = stablehlo.convert %base32 : (tensor<4xi32>) -> tensor<4xi64>
  %idx1_64 = stablehlo.convert %idx1_32 : (tensor<4xi32>) -> tensor<4xi64>
  %i0 = stablehlo.reshape %base64 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1_64 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_narrow_add_widening_ok(
// CHECK:       %[[TABLE2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<16xf64>) -> tensor<8x2xf64>
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}}) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}>

// Potentially wrapping narrow i8 add before widening convert to i64 must not
// be crossed in extractBaseAndConstOffset.
func.func @fuse_strided_narrow_add_widening_wrap_rejected(%table: tensor<16xf64>, %row8: tensor<4xi8>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %c1 = stablehlo.constant dense<1> : tensor<4xi8>
  %base8 = stablehlo.multiply %row8, %c2 : tensor<4xi8>
  %idx1_8 = stablehlo.add %base8, %c1 : tensor<4xi8>
  %base64 = stablehlo.convert %base8 : (tensor<4xi8>) -> tensor<4xi64>
  %idx1_64 = stablehlo.convert %idx1_8 : (tensor<4xi8>) -> tensor<4xi64>
  %i0 = stablehlo.reshape %base64 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1_64 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_narrow_add_widening_wrap_rejected(
// CHECK-NOT:   tensor<8x2xf64>
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"

// Signedness conversion ui8 -> i8 on tensor<400xf64> (numRows = 200): i8 range
// is [-128, 127], so LT 0 clamp is emitted and GE 200 is not emitted (no
// truncated GE -56).
func.func @fuse_strided_signedness_convert_ui8_to_i8(%table: tensor<400xf64>, %u: tensor<4xui8>) -> tensor<4xf64> {
  %s = stablehlo.convert %u : (tensor<4xui8>) -> tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %c1 = stablehlo.constant dense<1> : tensor<4xi8>
  %base = stablehlo.multiply %s, %c2 : tensor<4xi8>
  %idx1 = stablehlo.add %base, %c1 : tensor<4xi8>
  %i0 = stablehlo.reshape %base : (tensor<4xi8>) -> tensor<4x1xi8>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi8>) -> tensor<4x1xi8>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<400xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<400xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_signedness_convert_ui8_to_i8(
// CHECK:       %[[TABLE2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<400xf64>) -> tensor<200x2xf64>
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}})
// CHECK:       stablehlo.compare LT, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
// CHECK-NOT:   stablehlo.compare GE

// Boolean i1 -> i64 converts to {0, 1} (not {-1, 0}): with targetRowShift = 1
// on tensor<4xf64> (numRows = 2), row + 1 is in [1, 2], so GE 2 clamp must be
// emitted.
func.func @fuse_strided_bool_i1_convert_clamped(%table: tensor<4xf64>, %b: tensor<4xi1>) -> tensor<4xf64> {
  %row = stablehlo.convert %b : (tensor<4xi1>) -> tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %base = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %idx0 = stablehlo.add %base, %c2 : tensor<4xi64>
  %idx1 = stablehlo.add %base, %c3 : tensor<4xi64>
  %i0 = stablehlo.reshape %idx0 : (tensor<4xi64>) -> tensor<4x1xi64>
  %i1 = stablehlo.reshape %idx1 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_bool_i1_convert_clamped(
// CHECK:       %[[TABLE2D:.+]] = stablehlo.reshape %{{.+}} : (tensor<4xf64>) -> tensor<2x2xf64>
// CHECK:       "stablehlo.gather"(%[[TABLE2D]], %{{.+}})
// CHECK-NOT:   stablehlo.compare LT
// CHECK:       stablehlo.compare GE, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>

// SmallBatchedGatherToSelect with row * 2 + 0 on tensor<4x4xf64>: tests
// col != numCols - 1 high-end clamping (col 3 fallback) and choice == 0 &&
// col == 0 LE selection.
func.func @small_batched_gather_strided_col0_le(%vals: tensor<4x4xf64>, %row: tensor<4xi64>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %scaled = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %i = stablehlo.reshape %scaled : (tensor<4xi64>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%vals, %i) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x4xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_strided_col0_le(
// CHECK-NOT:   stablehlo.gather
// CHECK-DAG:   stablehlo.slice %{{.+}} [0:4, 0:1] : (tensor<4x4xf64>) -> tensor<4x1xf64>
// CHECK-DAG:   stablehlo.slice %{{.+}} [0:4, 2:3] : (tensor<4x4xf64>) -> tensor<4x1xf64>
// CHECK-DAG:   stablehlo.slice %{{.+}} [0:4, 3:4] : (tensor<4x4xf64>) -> tensor<4x1xf64>
// CHECK:       stablehlo.compare EQ, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       stablehlo.select
// CHECK:       stablehlo.compare LE, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       stablehlo.select
// CHECK-NOT:   stablehlo.compare LT

// SmallBatchedGatherToSelect with non-negative row (iota) on row * 2 + 1
// elides the LT 0 negative-clamp select.
func.func @small_batched_gather_strided_nonneg_elides_lt0(%vals: tensor<4x4xf64>) -> tensor<4xf64> {
  %row = stablehlo.iota dim = 0 : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4xi64>
  %scaled = stablehlo.multiply %row, %c2 : tensor<4xi64>
  %idx = stablehlo.add %scaled, %c1 : tensor<4xi64>
  %i = stablehlo.reshape %idx : (tensor<4xi64>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%vals, %i) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x4xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_strided_nonneg_elides_lt0(
// CHECK-NOT:   stablehlo.gather
// CHECK-NOT:   stablehlo.compare LT
// CHECK:       stablehlo.compare EQ, %{{.+}}, %{{.+}}, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK:       stablehlo.select

// Unsigned SmallBatchedGatherToSelect (ui64 indices): uses UNSIGNED
// comparisons and emits neither LE nor LT 0 selects.
func.func @small_batched_gather_unsigned(%vals: tensor<4x4xf64>, %row: tensor<4xui64>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xui64>
  %c1 = stablehlo.constant dense<1> : tensor<4xui64>
  %scaled = stablehlo.multiply %row, %c2 : tensor<4xui64>
  %idx = stablehlo.add %scaled, %c1 : tensor<4xui64>
  %i = stablehlo.reshape %idx : (tensor<4xui64>) -> tensor<4x1xui64>
  %g = "stablehlo.gather"(%vals, %i) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x4xf64>, tensor<4x1xui64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}

// CHECK-LABEL: func.func @small_batched_gather_unsigned(
// CHECK-NOT:   stablehlo.gather
// CHECK-NOT:   stablehlo.compare LE
// CHECK-NOT:   stablehlo.compare LT
// CHECK:       stablehlo.compare EQ, %{{.+}}, %{{.+}}, UNSIGNED : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xi1>
// CHECK:       stablehlo.select

// Gapped columns (cols 0 and 2 of stride 4) are not fused because they do not
// form a strictly contiguous column span.
func.func @fuse_strided_gapped_not_fused(%table: tensor<32xf64>, %row: tensor<4xi64>) -> tensor<4xf64> {
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4xi64>
  %base = stablehlo.multiply %row, %c4 : tensor<4xi64>
  %idx2 = stablehlo.add %base, %c2 : tensor<4xi64>
  %i0 = stablehlo.reshape %base : (tensor<4xi64>) -> tensor<4x1xi64>
  %i2 = stablehlo.reshape %idx2 : (tensor<4xi64>) -> tensor<4x1xi64>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %g2 = "stablehlo.gather"(%table, %i2) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<32xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g2 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_gapped_not_fused(
// CHECK-NOT:   tensor<8x4xf64>
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"

// Chained same-width i8 adds whose sum (240) exceeds i8 bounds must stop
// accumulating before overflowing i8 (preventing truncated targetRowShift).
func.func @fuse_strided_chained_i8_add_no_truncate(%table: tensor<16xf64>, %row: tensor<4xi8>) -> tensor<4xf64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %c120 = stablehlo.constant dense<120> : tensor<4xi8>
  %c1 = stablehlo.constant dense<1> : tensor<4xi8>
  %base = stablehlo.multiply %row, %c2 : tensor<4xi8>
  %a1 = stablehlo.add %base, %c120 : tensor<4xi8>
  %a2 = stablehlo.add %a1, %c120 : tensor<4xi8>
  %a3 = stablehlo.add %a2, %c1 : tensor<4xi8>
  %i0 = stablehlo.reshape %a2 : (tensor<4xi8>) -> tensor<4x1xi8>
  %i1 = stablehlo.reshape %a3 : (tensor<4xi8>) -> tensor<4x1xi8>
  %g0 = "stablehlo.gather"(%table, %i0) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  %g1 = "stablehlo.gather"(%table, %i1) <{
    dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<16xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  %sum = stablehlo.add %g0, %g1 : tensor<4xf64>
  return %sum : tensor<4xf64>
}

// CHECK-LABEL: func.func @fuse_strided_chained_i8_add_no_truncate(
// CHECK-NOT:   tensor<8x2xf64>
// CHECK:       "stablehlo.gather"
// CHECK:       "stablehlo.gather"
