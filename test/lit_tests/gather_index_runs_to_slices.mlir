// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Gathers whose constant start indices read the operand in a few runs, each a
// box, become slices of the runs, reversed where read backwards, concatenated.

// A fold: level 1 + k and row 4 of %x, at column 18 - n wrapped into the
// interior [1, 18], with n = a + 4 * b over the result's dimensions (k, a, b).
// The wrap falls inside the last row of b, so a and b flatten into the runs.
func.func @fold_wrap(%x: tensor<4x6x20xf32>) -> tensor<2x4x5xf32> {
  %k = stablehlo.constant dense<[[[[1], [1], [1], [1], [1]], [[1], [1], [1], [1], [1]], [[1], [1], [1], [1], [1]], [[1], [1], [1], [1], [1]]],
                                 [[[2], [2], [2], [2], [2]], [[2], [2], [2], [2], [2]], [[2], [2], [2], [2], [2]], [[2], [2], [2], [2], [2]]]]> : tensor<2x4x5x1xi64>
  %j = stablehlo.constant dense<4> : tensor<2x4x5x1xi64>
  %i = stablehlo.constant dense<[[[[18], [14], [10], [6], [2]], [[17], [13], [9], [5], [1]], [[16], [12], [8], [4], [18]], [[15], [11], [7], [3], [17]]],
                                 [[[18], [14], [10], [6], [2]], [[17], [13], [9], [5], [1]], [[16], [12], [8], [4], [18]], [[15], [11], [7], [3], [17]]]]> : tensor<2x4x5x1xi64>
  %idx = stablehlo.concatenate %k, %j, %i, dim = 3 : (tensor<2x4x5x1xi64>, tensor<2x4x5x1xi64>, tensor<2x4x5x1xi64>) -> tensor<2x4x5x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<4x6x20xf32>, tensor<2x4x5x3xi64>) -> tensor<2x4x5xf32>
  return %g : tensor<2x4x5xf32>
}
// CHECK-LABEL: func.func @fold_wrap(
// CHECK-SAME: %[[X:.+]]: tensor<4x6x20xf32>)
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %[[X]] [1:3, 4:5, 1:19] : (tensor<4x6x20xf32>) -> tensor<2x1x18xf32>
// CHECK-NEXT: %[[R0:.+]] = stablehlo.reverse %[[S0]], dims = [2] : tensor<2x1x18xf32>
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[X]] [1:3, 4:5, 17:19] : (tensor<4x6x20xf32>) -> tensor<2x1x2xf32>
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reverse %[[S1]], dims = [2] : tensor<2x1x2xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[R0]], %[[R1]], dim = 2 : (tensor<2x1x18xf32>, tensor<2x1x2xf32>) -> tensor<2x1x20xf32>
// CHECK-NEXT: %[[BA:.+]] = stablehlo.reshape %[[CAT]] : (tensor<2x1x20xf32>) -> tensor<2x5x4xf32>
// CHECK-NEXT: %[[AB:.+]] = stablehlo.transpose %[[BA]], dims = [0, 2, 1] : (tensor<2x5x4xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT: return %[[AB]]

// Column 2 reads its periodic image, column 7. The indices are computed.
func.func @halo_column(%x: tensor<1x6x9xf32>) -> tensor<1x4x8xf32> {
  %mask = stablehlo.constant dense<[false, false, true, false, false, false, false, false]> : tensor<8xi1>
  %wrap = stablehlo.broadcast_in_dim %mask, dims = [2] : (tensor<8xi1>) -> tensor<1x4x8x1xi1>
  %col = stablehlo.iota dim = 2 : tensor<1x4x8x1xi64>
  %image = stablehlo.constant dense<7> : tensor<1x4x8x1xi64>
  %i = stablehlo.select %wrap, %image, %col : tensor<1x4x8x1xi1>, tensor<1x4x8x1xi64>
  %row = stablehlo.iota dim = 1 : tensor<1x4x8x1xi64>
  %one = stablehlo.constant dense<1> : tensor<1x4x8x1xi64>
  %j = stablehlo.add %row, %one : tensor<1x4x8x1xi64>
  %k = stablehlo.constant dense<0> : tensor<1x4x8x1xi64>
  %idx = stablehlo.concatenate %k, %j, %i, dim = 3 : (tensor<1x4x8x1xi64>, tensor<1x4x8x1xi64>, tensor<1x4x8x1xi64>) -> tensor<1x4x8x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<1x6x9xf32>, tensor<1x4x8x3xi64>) -> tensor<1x4x8xf32>
  return %g : tensor<1x4x8xf32>
}
// CHECK-LABEL: func.func @halo_column(
// CHECK-SAME: %[[X:.+]]: tensor<1x6x9xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 0:2] : (tensor<1x6x9xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 7:8] : (tensor<1x6x9xf32>) -> tensor<1x4x1xf32>
// CHECK-NEXT: %[[P2:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 3:8] : (tensor<1x6x9xf32>) -> tensor<1x4x5xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], %[[P2]], dim = 2 : (tensor<1x4x2xf32>, tensor<1x4x1xf32>, tensor<1x4x5xf32>) -> tensor<1x4x8xf32>
// CHECK-NEXT: return %[[CAT]]

// Four runs along the columns, the last one a row further down than the rest.
func.func @row_shift_in_last_column(%x: tensor<6x9xf32>) -> tensor<3x8xf32> {
  %idx = stablehlo.constant dense<[[[1, 2], [1, 3], [1, 4], [1, 1], [1, 6], [1, 7], [1, 8], [2, 0]],
                                   [[2, 2], [2, 3], [2, 4], [2, 1], [2, 6], [2, 7], [2, 8], [3, 0]],
                                   [[3, 2], [3, 3], [3, 4], [3, 1], [3, 6], [3, 7], [3, 8], [4, 0]]]> : tensor<3x8x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<6x9xf32>, tensor<3x8x2xi64>) -> tensor<3x8xf32>
  return %g : tensor<3x8xf32>
}
// CHECK-LABEL: func.func @row_shift_in_last_column(
// CHECK-SAME: %[[X:.+]]: tensor<6x9xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [1:4, 2:5] : (tensor<6x9xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [1:4, 1:2] : (tensor<6x9xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[P2:.+]] = stablehlo.slice %[[X]] [1:4, 6:9] : (tensor<6x9xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[P3:.+]] = stablehlo.slice %[[X]] [2:5, 0:1] : (tensor<6x9xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], %[[P2]], %[[P3]], dim = 1 : (tensor<3x3xf32>, tensor<3x1xf32>, tensor<3x3xf32>, tensor<3x1xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: return %[[CAT]]

// Row r + n / 8 and column n mod 8, with n = t + 4 * b over the result's
// dimensions (r, b, t): a row of %x after another. The rows are cut where b and
// t flatten into the runs; flattening b and r instead gives four runs, of a
// half row each.
func.func @row_of_two_blocks(%x: tensor<4x8xf32>) -> tensor<3x4x4xf32> {
  %idx = stablehlo.constant dense<[[[[0, 0], [0, 1], [0, 2], [0, 3]], [[0, 4], [0, 5], [0, 6], [0, 7]], [[1, 0], [1, 1], [1, 2], [1, 3]], [[1, 4], [1, 5], [1, 6], [1, 7]]],
                                   [[[1, 0], [1, 1], [1, 2], [1, 3]], [[1, 4], [1, 5], [1, 6], [1, 7]], [[2, 0], [2, 1], [2, 2], [2, 3]], [[2, 4], [2, 5], [2, 6], [2, 7]]],
                                   [[[2, 0], [2, 1], [2, 2], [2, 3]], [[2, 4], [2, 5], [2, 6], [2, 7]], [[3, 0], [3, 1], [3, 2], [3, 3]], [[3, 4], [3, 5], [3, 6], [3, 7]]]]> : tensor<3x4x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x8xf32>, tensor<3x4x4x2xi64>) -> tensor<3x4x4xf32>
  return %g : tensor<3x4x4xf32>
}
// CHECK-LABEL: func.func @row_of_two_blocks(
// CHECK-SAME: %[[X:.+]]: tensor<4x8xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [0:3, 0:8] : (tensor<4x8xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [1:4, 0:8] : (tensor<4x8xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], dim = 1 : (tensor<3x8xf32>, tensor<3x8xf32>) -> tensor<3x16xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[CAT]] : (tensor<3x16xf32>) -> tensor<3x4x4xf32>
// CHECK-NEXT: return %[[R]]

// Whole rows through an offset dimension; row 4 is read twice.
func.func @rows_with_offset_dim(%x: tensor<6x3xf32>) -> tensor<6x3xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [4], [4], [5]]> : tensor<6x1xi32>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>}> : (tensor<6x3xf32>, tensor<6x1xi32>) -> tensor<6x3xf32>
  return %g : tensor<6x3xf32>
}
// CHECK-LABEL: func.func @rows_with_offset_dim(
// CHECK-SAME: %[[X:.+]]: tensor<6x3xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [0:3, 0:3] : (tensor<6x3xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [4:5, 0:3] : (tensor<6x3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[P2:.+]] = stablehlo.slice %[[X]] [4:6, 0:3] : (tensor<6x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], %[[P2]], dim = 0 : (tensor<3x3xf32>, tensor<1x3xf32>, tensor<2x3xf32>) -> tensor<6x3xf32>
// CHECK-NEXT: return %[[CAT]]

// (a + 4 * b + 10) mod 12 over the result's dimensions (a, b): both lines
// through the origin cross the wrap, and b is the outer dimension of the runs.
// The index vector dimension comes first.
func.func @wrap_in_first_row(%x: tensor<12xf32>) -> tensor<4x3xf32> {
  %idx = stablehlo.constant dense<[[[10, 2, 6], [11, 3, 7], [0, 4, 8], [1, 5, 9]]]> : tensor<1x4x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 0>, slice_sizes = array<i64: 1>}> : (tensor<12xf32>, tensor<1x4x3xi64>) -> tensor<4x3xf32>
  return %g : tensor<4x3xf32>
}
// CHECK-LABEL: func.func @wrap_in_first_row(
// CHECK-SAME: %[[X:.+]]: tensor<12xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [10:12] : (tensor<12xf32>) -> tensor<2xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [0:10] : (tensor<12xf32>) -> tensor<10xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], dim = 0 : (tensor<2xf32>, tensor<10xf32>) -> tensor<12xf32>
// CHECK-NEXT: %[[BA:.+]] = stablehlo.reshape %[[CAT]] : (tensor<12xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: %[[AB:.+]] = stablehlo.transpose %[[BA]], dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: return %[[AB]]

// Rows 4, 3, 2 along the result's second dimension and columns 4, 5, 0, 1
// along its first.
func.func @reversed_rows_wrapped_columns(%x: tensor<5x6xf32>) -> tensor<4x3xf32> {
  %idx = stablehlo.constant dense<[[[4, 4], [3, 4], [2, 4]],
                                   [[4, 5], [3, 5], [2, 5]],
                                   [[4, 0], [3, 0], [2, 0]],
                                   [[4, 1], [3, 1], [2, 1]]]> : tensor<4x3x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<4x3x2xi64>) -> tensor<4x3xf32>
  return %g : tensor<4x3xf32>
}
// CHECK-LABEL: func.func @reversed_rows_wrapped_columns(
// CHECK-SAME: %[[X:.+]]: tensor<5x6xf32>)
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %[[X]] [2:5, 4:6] : (tensor<5x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[R0:.+]] = stablehlo.reverse %[[S0]], dims = [0] : tensor<3x2xf32>
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[X]] [2:5, 0:2] : (tensor<5x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reverse %[[S1]], dims = [0] : tensor<3x2xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[R0]], %[[R1]], dim = 1 : (tensor<3x2xf32>, tensor<3x2xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[CAT]], dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: return %[[T]]

// Two pairs of rows; the indexed dimension is not collapsed.
func.func @uncollapsed_rows(%x: tensor<8x3xf32>) -> tensor<4x1x3xf32> {
  %idx = stablehlo.constant dense<[[6], [7], [2], [3]]> : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>}> : (tensor<8x3xf32>, tensor<4x1xi64>) -> tensor<4x1x3xf32>
  return %g : tensor<4x1x3xf32>
}
// CHECK-LABEL: func.func @uncollapsed_rows(
// CHECK-SAME: %[[X:.+]]: tensor<8x3xf32>)
// CHECK-NEXT: %[[P0:.+]] = stablehlo.slice %[[X]] [6:8, 0:3] : (tensor<8x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[X]] [2:4, 0:3] : (tensor<8x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], dim = 0 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[CAT]] : (tensor<4x3xf32>) -> tensor<4x1x3xf32>
// CHECK-NEXT: return %[[R]]

// One run: rows 1 and 2 along the result's second dimension and columns 5, 4,
// 3 along its first.
func.func @reversed_block(%x: tensor<5x6xf32>) -> tensor<3x2xf32> {
  %idx = stablehlo.constant dense<[[[1, 5], [2, 5]],
                                   [[1, 4], [2, 4]],
                                   [[1, 3], [2, 3]]]> : tensor<3x2x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x2x2xi64>) -> tensor<3x2xf32>
  return %g : tensor<3x2xf32>
}
// CHECK-LABEL: func.func @reversed_block(
// CHECK-SAME: %[[X:.+]]: tensor<5x6xf32>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [1:3, 3:6] : (tensor<5x6xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[R:.+]] = stablehlo.reverse %[[S]], dims = [1] : tensor<2x3xf32>
// CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[R]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: return %[[T]]

// No dimension is indexed: the one point of the index grid reads the whole
// operand.
func.func @no_indexed_dimension(%x: tensor<3xf32>) -> tensor<1x3xf32> {
  %idx = stablehlo.constant dense<> : tensor<1x0xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], index_vector_dim = 1>, slice_sizes = array<i64: 3>}> : (tensor<3xf32>, tensor<1x0xi64>) -> tensor<1x3xf32>
  return %g : tensor<1x3xf32>
}
// CHECK-LABEL: func.func @no_indexed_dimension(
// CHECK-SAME: %[[X:.+]]: tensor<3xf32>)
// CHECK-NEXT: %[[R:.+]] = stablehlo.reshape %[[X]] : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: return %[[R]]

// The gathers below are left alone.

// Indices that are not constant.
func.func @negative_dynamic_indices(%x: tensor<8xf32>, %idx: tensor<4x1xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @negative_dynamic_indices(
// CHECK: stablehlo.gather

// Indices that are neither constants nor computed from constants.
func.func @negative_opaque_indices(%x: tensor<8xf32>) -> tensor<4xf32> {
  %idx = stablehlo.custom_call @make_indices() : () -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @negative_opaque_indices(
// CHECK: stablehlo.gather

// Indices computed from constants by an operation that is not evaluated.
func.func @negative_unevaluated_indices(%x: tensor<8xf32>) -> tensor<4xf32> {
  %c = stablehlo.constant dense<[[5], [6], [0], [-1]]> : tensor<4x1xi64>
  %idx = stablehlo.abs %c : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @negative_unevaluated_indices(
// CHECK: stablehlo.gather

// Computed indices of more elements than are evaluated.
func.func @negative_large_computed_indices(%x: tensor<70000xf32>) -> tensor<70000xf32> {
  %i = stablehlo.iota dim = 0 : tensor<70000x1xi64>
  %c5 = stablehlo.constant dense<5> : tensor<70000x1xi64>
  %n = stablehlo.constant dense<70000> : tensor<70000x1xi64>
  %shifted = stablehlo.add %i, %c5 : tensor<70000x1xi64>
  %idx = stablehlo.remainder %shifted, %n : tensor<70000x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<70000xf32>, tensor<70000x1xi64>) -> tensor<70000xf32>
  return %g : tensor<70000xf32>
}
// CHECK-LABEL: func.func @negative_large_computed_indices(
// CHECK: stablehlo.gather

// Runs of stride 2: each index is a run of its own.
func.func @negative_stride_two(%x: tensor<10xf32>) -> tensor<10xf32> {
  %idx = stablehlo.constant dense<[[0], [2], [4], [6], [8], [1], [3], [5], [7], [9]]> : tensor<10x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<10xf32>, tensor<10x1xi64>) -> tensor<10xf32>
  return %g : tensor<10xf32>
}
// CHECK-LABEL: func.func @negative_stride_two(
// CHECK: stablehlo.gather

// One run more than the rewrite splits into.
func.func @negative_five_runs(%x: tensor<10xf32>) -> tensor<10xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [4], [5], [2], [3], [8], [9], [6], [7]]> : tensor<10x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<10xf32>, tensor<10x1xi64>) -> tensor<10xf32>
  return %g : tensor<10xf32>
}
// CHECK-LABEL: func.func @negative_five_runs(
// CHECK: stablehlo.gather

// The index 8 is past the end; the gather clamps it to 7.
func.func @negative_index_past_end(%x: tensor<8xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[[6], [7], [8], [0], [1]]> : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}
// CHECK-LABEL: func.func @negative_index_past_end(
// CHECK: stablehlo.gather

// The index -1 is before the start; the gather clamps it to 0.
func.func @negative_index_before_start(%x: tensor<8xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[[-1], [0], [1], [5], [6]]> : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}
// CHECK-LABEL: func.func @negative_index_before_start(
// CHECK: stablehlo.gather

// Row u and columns 2, 3, 0, 1 along the lines through the origin, but the
// last index reads column 0 where the runs would read column 1.
func.func @negative_mismatch_off_the_lines(%x: tensor<4x4xf32>) -> tensor<3x4xf32> {
  %idx = stablehlo.constant dense<[[[0, 2], [0, 3], [0, 0], [0, 1]],
                                   [[1, 2], [1, 3], [1, 0], [1, 1]],
                                   [[2, 2], [2, 3], [2, 0], [2, 0]]]> : tensor<3x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x4xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @negative_mismatch_off_the_lines(
// CHECK: stablehlo.gather

// The same indices along both rows of the result: a broadcast, not a slice.
func.func @negative_repeated_indices(%x: tensor<8xf32>) -> tensor<2x4xf32> {
  %idx = stablehlo.constant dense<[[[5], [6], [0], [1]], [[5], [6], [0], [1]]]> : tensor<2x4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<2x4x1xi64>) -> tensor<2x4xf32>
  return %g : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @negative_repeated_indices(
// CHECK: stablehlo.gather

// Three dimensions of the indices would have to be flattened into the runs.
func.func @negative_three_split_dims(%x: tensor<8xf32>) -> tensor<2x2x2xf32> {
  %idx = stablehlo.constant dense<[[[[0], [3]], [[5], [2]]], [[[7], [1]], [[4], [6]]]]> : tensor<2x2x2x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<2x2x2x1xi64>) -> tensor<2x2x2xf32>
  return %g : tensor<2x2x2xf32>
}
// CHECK-LABEL: func.func @negative_three_split_dims(
// CHECK: stablehlo.gather

// Three rows that do not follow one another: a run each.
func.func @negative_scattered_rows(%x: tensor<8x3xf32>) -> tensor<3x3xf32> {
  %idx = stablehlo.constant dense<[[6], [2], [5]]> : tensor<3x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>}> : (tensor<8x3xf32>, tensor<3x1xi64>) -> tensor<3x3xf32>
  return %g : tensor<3x3xf32>
}
// CHECK-LABEL: func.func @negative_scattered_rows(
// CHECK: stablehlo.gather

// Three runs of five indices: fewer than two indices a run.
func.func @negative_short_runs(%x: tensor<8xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [5], [6], [5]]> : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}
// CHECK-LABEL: func.func @negative_short_runs(
// CHECK: stablehlo.gather

// A window of two elements at each index.
func.func @negative_window(%x: tensor<8xf32>) -> tensor<4x2xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [0], [1]]> : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 2>}> : (tensor<8xf32>, tensor<4x1xi64>) -> tensor<4x2xf32>
  return %g : tensor<4x2xf32>
}
// CHECK-LABEL: func.func @negative_window(
// CHECK: stablehlo.gather

// A batching dimension.
func.func @negative_batching_dim(%x: tensor<3x8xf32>) -> tensor<3x4xf32> {
  %idx = stablehlo.constant dense<[[[5], [6], [0], [1]], [[5], [6], [0], [1]], [[5], [6], [0], [1]]]> : tensor<3x4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<3x8xf32>, tensor<3x4x1xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @negative_batching_dim(
// CHECK: stablehlo.gather

// Each operand holds 0, 1, 2, ... in row-major order.
func.func @main() {
  %f480 = stablehlo.iota dim = 0 : tensor<480xf32>
  %x0 = stablehlo.reshape %f480 : (tensor<480xf32>) -> tensor<4x6x20xf32>
  %r0 = func.call @fold_wrap(%x0) : (tensor<4x6x20xf32>) -> tensor<2x4x5xf32>
  %e0 = stablehlo.constant dense<[[[218.0, 214.0, 210.0, 206.0, 202.0], [217.0, 213.0, 209.0, 205.0, 201.0], [216.0, 212.0, 208.0, 204.0, 218.0], [215.0, 211.0, 207.0, 203.0, 217.0]],
                                  [[338.0, 334.0, 330.0, 326.0, 322.0], [337.0, 333.0, 329.0, 325.0, 321.0], [336.0, 332.0, 328.0, 324.0, 338.0], [335.0, 331.0, 327.0, 323.0, 337.0]]]> : tensor<2x4x5xf32>
  "check.expect_eq"(%r0, %e0) : (tensor<2x4x5xf32>, tensor<2x4x5xf32>) -> ()

  %f54 = stablehlo.iota dim = 0 : tensor<54xf32>
  %x1 = stablehlo.reshape %f54 : (tensor<54xf32>) -> tensor<1x6x9xf32>
  %r1 = func.call @halo_column(%x1) : (tensor<1x6x9xf32>) -> tensor<1x4x8xf32>
  %e1 = stablehlo.constant dense<[[[9.0, 10.0, 16.0, 12.0, 13.0, 14.0, 15.0, 16.0],
                                   [18.0, 19.0, 25.0, 21.0, 22.0, 23.0, 24.0, 25.0],
                                   [27.0, 28.0, 34.0, 30.0, 31.0, 32.0, 33.0, 34.0],
                                   [36.0, 37.0, 43.0, 39.0, 40.0, 41.0, 42.0, 43.0]]]> : tensor<1x4x8xf32>
  "check.expect_eq"(%r1, %e1) : (tensor<1x4x8xf32>, tensor<1x4x8xf32>) -> ()

  %x2 = stablehlo.reshape %f54 : (tensor<54xf32>) -> tensor<6x9xf32>
  %r2 = func.call @row_shift_in_last_column(%x2) : (tensor<6x9xf32>) -> tensor<3x8xf32>
  %e2 = stablehlo.constant dense<[[11.0, 12.0, 13.0, 10.0, 15.0, 16.0, 17.0, 18.0],
                                  [20.0, 21.0, 22.0, 19.0, 24.0, 25.0, 26.0, 27.0],
                                  [29.0, 30.0, 31.0, 28.0, 33.0, 34.0, 35.0, 36.0]]> : tensor<3x8xf32>
  "check.expect_eq"(%r2, %e2) : (tensor<3x8xf32>, tensor<3x8xf32>) -> ()

  %f18 = stablehlo.iota dim = 0 : tensor<18xf32>
  %x3 = stablehlo.reshape %f18 : (tensor<18xf32>) -> tensor<6x3xf32>
  %r3 = func.call @rows_with_offset_dim(%x3) : (tensor<6x3xf32>) -> tensor<6x3xf32>
  %e3 = stablehlo.constant dense<[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0], [12.0, 13.0, 14.0], [12.0, 13.0, 14.0], [15.0, 16.0, 17.0]]> : tensor<6x3xf32>
  "check.expect_eq"(%r3, %e3) : (tensor<6x3xf32>, tensor<6x3xf32>) -> ()

  %x4 = stablehlo.iota dim = 0 : tensor<12xf32>
  %r4 = func.call @wrap_in_first_row(%x4) : (tensor<12xf32>) -> tensor<4x3xf32>
  %e4 = stablehlo.constant dense<[[10.0, 2.0, 6.0], [11.0, 3.0, 7.0], [0.0, 4.0, 8.0], [1.0, 5.0, 9.0]]> : tensor<4x3xf32>
  "check.expect_eq"(%r4, %e4) : (tensor<4x3xf32>, tensor<4x3xf32>) -> ()

  %f30 = stablehlo.iota dim = 0 : tensor<30xf32>
  %x5 = stablehlo.reshape %f30 : (tensor<30xf32>) -> tensor<5x6xf32>
  %r5 = func.call @reversed_rows_wrapped_columns(%x5) : (tensor<5x6xf32>) -> tensor<4x3xf32>
  %e5 = stablehlo.constant dense<[[28.0, 22.0, 16.0], [29.0, 23.0, 17.0], [24.0, 18.0, 12.0], [25.0, 19.0, 13.0]]> : tensor<4x3xf32>
  "check.expect_eq"(%r5, %e5) : (tensor<4x3xf32>, tensor<4x3xf32>) -> ()

  %f24 = stablehlo.iota dim = 0 : tensor<24xf32>
  %x6 = stablehlo.reshape %f24 : (tensor<24xf32>) -> tensor<8x3xf32>
  %r6 = func.call @uncollapsed_rows(%x6) : (tensor<8x3xf32>) -> tensor<4x1x3xf32>
  %e6 = stablehlo.constant dense<[[[18.0, 19.0, 20.0]], [[21.0, 22.0, 23.0]], [[6.0, 7.0, 8.0]], [[9.0, 10.0, 11.0]]]> : tensor<4x1x3xf32>
  "check.expect_eq"(%r6, %e6) : (tensor<4x1x3xf32>, tensor<4x1x3xf32>) -> ()

  %r7 = func.call @reversed_block(%x5) : (tensor<5x6xf32>) -> tensor<3x2xf32>
  %e7 = stablehlo.constant dense<[[11.0, 17.0], [10.0, 16.0], [9.0, 15.0]]> : tensor<3x2xf32>
  "check.expect_eq"(%r7, %e7) : (tensor<3x2xf32>, tensor<3x2xf32>) -> ()

  %f32 = stablehlo.iota dim = 0 : tensor<32xf32>
  %x8 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<4x8xf32>
  %r8 = func.call @row_of_two_blocks(%x8) : (tensor<4x8xf32>) -> tensor<3x4x4xf32>
  %e8 = stablehlo.constant dense<[[[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0]],
                                  [[8.0, 9.0, 10.0, 11.0], [12.0, 13.0, 14.0, 15.0], [16.0, 17.0, 18.0, 19.0], [20.0, 21.0, 22.0, 23.0]],
                                  [[16.0, 17.0, 18.0, 19.0], [20.0, 21.0, 22.0, 23.0], [24.0, 25.0, 26.0, 27.0], [28.0, 29.0, 30.0, 31.0]]]> : tensor<3x4x4xf32>
  "check.expect_eq"(%r8, %e8) : (tensor<3x4x4xf32>, tensor<3x4x4xf32>) -> ()
  return
}
