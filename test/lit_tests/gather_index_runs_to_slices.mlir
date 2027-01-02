// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_of_scatter_simplify;gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=ORDER
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Gathers whose constant start indices read the operand in a few runs, each a
// box or cut in turn into runs along another dimension, become the boxes
// concatenated. Each box is rewritten as gather_op_canon rewrites the gather
// of a box: into a slice, reversed where it is read backwards, that a reshape
// and a broadcast_in_dim lay out as the gather's result.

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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:3, 4:5, 1:19] : (tensor<4x6x20xf32>) -> tensor<2x1x18xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reverse %[[V0]], dims = [2] : tensor<2x1x18xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.reshape %[[V1]] : (tensor<2x1x18xf32>) -> tensor<2x18xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[X]] [1:3, 4:5, 17:19] : (tensor<4x6x20xf32>) -> tensor<2x1x2xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reverse %[[V3]], dims = [2] : tensor<2x1x2xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.reshape %[[V4]] : (tensor<2x1x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.concatenate %[[V2]], %[[V5]], dim = 1 : (tensor<2x18xf32>, tensor<2x2xf32>) -> tensor<2x20xf32>
// CHECK-NEXT: %[[V7:.+]] = stablehlo.reshape %[[V6]] : (tensor<2x20xf32>) -> tensor<2x5x4xf32>
// CHECK-NEXT: %[[V8:.+]] = stablehlo.transpose %[[V7]], dims = [0, 2, 1] : (tensor<2x5x4xf32>) -> tensor<2x4x5xf32>
// CHECK-NEXT: return %[[V8]]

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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 0:2] : (tensor<1x6x9xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<1x4x2xf32>) -> tensor<4x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1, 2] : (tensor<4x2xf32>) -> tensor<1x4x2xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 7:8] : (tensor<1x6x9xf32>) -> tensor<1x4x1xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reshape %[[V3]] : (tensor<1x4x1xf32>) -> tensor<4xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [1] : (tensor<4xf32>) -> tensor<1x4x1xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.slice %[[X]] [0:1, 1:5, 3:8] : (tensor<1x6x9xf32>) -> tensor<1x4x5xf32>
// CHECK-NEXT: %[[V7:.+]] = stablehlo.reshape %[[V6]] : (tensor<1x4x5xf32>) -> tensor<4x5xf32>
// CHECK-NEXT: %[[V8:.+]] = stablehlo.broadcast_in_dim %[[V7]], dims = [1, 2] : (tensor<4x5xf32>) -> tensor<1x4x5xf32>
// CHECK-NEXT: %[[V9:.+]] = stablehlo.concatenate %[[V2]], %[[V5]], %[[V8]], dim = 2 : (tensor<1x4x2xf32>, tensor<1x4x1xf32>, tensor<1x4x5xf32>) -> tensor<1x4x8xf32>
// CHECK-NEXT: return %[[V9]]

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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:4, 2:5] : (tensor<6x9xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.slice %[[X]] [1:4, 1:2] : (tensor<6x9xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.reshape %[[V1]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [0] : (tensor<3xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.slice %[[X]] [1:4, 6:9] : (tensor<6x9xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.slice %[[X]] [2:5, 0:1] : (tensor<6x9xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.reshape %[[V5]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V7:.+]] = stablehlo.broadcast_in_dim %[[V6]], dims = [0] : (tensor<3xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V8:.+]] = stablehlo.concatenate %[[V0]], %[[V3]], %[[V4]], %[[V7]], dim = 1 : (tensor<3x3xf32>, tensor<3x1xf32>, tensor<3x3xf32>, tensor<3x1xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: return %[[V8]]

// The first two positions read column 3 a row apart, and the row is not the
// same along the result's first dimension: a run moves a component that is,
// so the cut falls between the two.
func.func @row_step_before_run(%x: tensor<6x8xf32>) -> tensor<3x5xf32> {
  %idx = stablehlo.constant dense<[[[1, 3], [2, 3], [2, 4], [2, 5], [2, 6]],
                                   [[2, 3], [3, 3], [3, 4], [3, 5], [3, 6]],
                                   [[3, 3], [4, 3], [4, 4], [4, 5], [4, 6]]]> : tensor<3x5x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<6x8xf32>, tensor<3x5x2xi64>) -> tensor<3x5xf32>
  return %g : tensor<3x5xf32>
}
// CHECK-LABEL: func.func @row_step_before_run(
// CHECK-SAME: %[[X:.+]]: tensor<6x8xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:4, 3:4] : (tensor<6x8xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [0] : (tensor<3xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[X]] [2:5, 3:7] : (tensor<6x8xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.concatenate %[[V2]], %[[V3]], dim = 1 : (tensor<3x1xf32>, tensor<3x4xf32>) -> tensor<3x5xf32>
// CHECK-NEXT: return %[[V4]]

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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [0:3, 0:8] : (tensor<4x8xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.slice %[[X]] [1:4, 0:8] : (tensor<4x8xf32>) -> tensor<3x8xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.concatenate %[[V0]], %[[V1]], dim = 1 : (tensor<3x8xf32>, tensor<3x8xf32>) -> tensor<3x16xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.reshape %[[V2]] : (tensor<3x16xf32>) -> tensor<3x4x4xf32>
// CHECK-NEXT: return %[[V3]]

// Whole rows through an offset dimension; row 4 is read twice.
func.func @rows_with_offset_dim(%x: tensor<6x3xf32>) -> tensor<6x3xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [4], [4], [5]]> : tensor<6x1xi32>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>}> : (tensor<6x3xf32>, tensor<6x1xi32>) -> tensor<6x3xf32>
  return %g : tensor<6x3xf32>
}
// CHECK-LABEL: func.func @rows_with_offset_dim(
// CHECK-SAME: %[[X:.+]]: tensor<6x3xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [0:3, 0:3] : (tensor<6x3xf32>) -> tensor<3x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.slice %[[X]] [4:5, 0:3] : (tensor<6x3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.reshape %[[V1]] : (tensor<1x3xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [1] : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.slice %[[X]] [4:6, 0:3] : (tensor<6x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.concatenate %[[V0]], %[[V3]], %[[V4]], dim = 0 : (tensor<3x3xf32>, tensor<1x3xf32>, tensor<2x3xf32>) -> tensor<6x3xf32>
// CHECK-NEXT: return %[[V5]]

// (a + 4 * b + 10) mod 12 over the result's dimensions (a, b): the wrap falls
// inside the first row of b, and b is the outer dimension of the runs. The
// index vector dimension comes first.
func.func @wrap_in_first_row(%x: tensor<12xf32>) -> tensor<4x3xf32> {
  %idx = stablehlo.constant dense<[[[10, 2, 6], [11, 3, 7], [0, 4, 8], [1, 5, 9]]]> : tensor<1x4x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 0>, slice_sizes = array<i64: 1>}> : (tensor<12xf32>, tensor<1x4x3xi64>) -> tensor<4x3xf32>
  return %g : tensor<4x3xf32>
}
// CHECK-LABEL: func.func @wrap_in_first_row(
// CHECK-SAME: %[[X:.+]]: tensor<12xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [10:12] : (tensor<12xf32>) -> tensor<2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.slice %[[X]] [0:10] : (tensor<12xf32>) -> tensor<10xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.concatenate %[[V0]], %[[V1]], dim = 0 : (tensor<2xf32>, tensor<10xf32>) -> tensor<12xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.reshape %[[V2]] : (tensor<12xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.transpose %[[V3]], dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: return %[[V4]]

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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [2:5, 4:6] : (tensor<5x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reverse %[[V0]], dims = [0] : tensor<3x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[X]] [2:5, 0:2] : (tensor<5x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reverse %[[V3]], dims = [0] : tensor<3x2xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.broadcast_in_dim %[[V4]], dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.concatenate %[[V2]], %[[V5]], dim = 0 : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: return %[[V6]]

// Rows 1, 3, 5 along the result's first dimension, which each box reads with
// a stride, and columns 4, 5, 0, 1 along its second.
func.func @strided_rows_wrapped_columns(%x: tensor<8x6xf32>) -> tensor<3x4xf32> {
  %idx = stablehlo.constant dense<[[[1, 4], [1, 5], [1, 0], [1, 1]],
                                   [[3, 4], [3, 5], [3, 0], [3, 1]],
                                   [[5, 4], [5, 5], [5, 0], [5, 1]]]> : tensor<3x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<8x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  return %g : tensor<3x4xf32>
}
// CHECK-LABEL: func.func @strided_rows_wrapped_columns(
// CHECK-SAME: %[[X:.+]]: tensor<8x6xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:6:2, 4:6] : (tensor<8x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.slice %[[X]] [1:6:2, 0:2] : (tensor<8x6xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.concatenate %[[V0]], %[[V1]], dim = 1 : (tensor<3x2xf32>, tensor<3x2xf32>) -> tensor<3x4xf32>
// CHECK-NEXT: return %[[V2]]

// The same two runs along both rows of the result: each box is broadcast.
func.func @repeated_indices(%x: tensor<8xf32>) -> tensor<2x4xf32> {
  %idx = stablehlo.constant dense<[[[5], [6], [0], [1]], [[5], [6], [0], [1]]]> : tensor<2x4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<2x4x1xi64>) -> tensor<2x4xf32>
  return %g : tensor<2x4xf32>
}
// CHECK-LABEL: func.func @repeated_indices(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [5:7] : (tensor<8xf32>) -> tensor<2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[X]] [0:2] : (tensor<8xf32>) -> tensor<2xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.concatenate %[[V1]], %[[V3]], dim = 1 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x4xf32>
// CHECK-NEXT: return %[[V4]]

// Two pairs of rows; the indexed dimension is not collapsed.
func.func @uncollapsed_rows(%x: tensor<8x3xf32>) -> tensor<4x1x3xf32> {
  %idx = stablehlo.constant dense<[[6], [7], [2], [3]]> : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 3>}> : (tensor<8x3xf32>, tensor<4x1xi64>) -> tensor<4x1x3xf32>
  return %g : tensor<4x1x3xf32>
}
// CHECK-LABEL: func.func @uncollapsed_rows(
// CHECK-SAME: %[[X:.+]]: tensor<8x3xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [6:8, 0:3] : (tensor<8x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0, 2] : (tensor<2x3xf32>) -> tensor<2x1x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[X]] [2:4, 0:3] : (tensor<8x3xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [0, 2] : (tensor<2x3xf32>) -> tensor<2x1x3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.concatenate %[[V1]], %[[V3]], dim = 0 : (tensor<2x1x3xf32>, tensor<2x1x3xf32>) -> tensor<4x1x3xf32>
// CHECK-NEXT: return %[[V4]]

// One box: rows 1 and 2 along the result's second dimension and columns 5, 4,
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
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:3, 3:6] : (tensor<5x6xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reverse %[[V0]], dims = [1] : tensor<2x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.broadcast_in_dim %[[V1]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: return %[[V2]]

// One box, whose indices are computed: rows (i + 3) mod 16, which do not wrap
// for i < 6.
func.func @computed_box(%x: tensor<16x2xf32>) -> tensor<6x2xf32> {
  %i = stablehlo.iota dim = 0 : tensor<6x1xi64>
  %three = stablehlo.constant dense<3> : tensor<6x1xi64>
  %n = stablehlo.constant dense<16> : tensor<6x1xi64>
  %shifted = stablehlo.add %i, %three : tensor<6x1xi64>
  %idx = stablehlo.remainder %shifted, %n : tensor<6x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<16x2xf32>, tensor<6x1xi64>) -> tensor<6x2xf32>
  return %g : tensor<6x2xf32>
}
// CHECK-LABEL: func.func @computed_box(
// CHECK-SAME: %[[X:.+]]: tensor<16x2xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [3:9, 0:2] : (tensor<16x2xf32>) -> tensor<6x2xf32>
// CHECK-NEXT: return %[[V0]]

// One box once two dimensions are flattened: rows 1 + a + 4 * b over the
// result's dimensions (a, b).
func.func @linearized_rows(%x: tensor<14x2xf32>) -> tensor<4x3x2xf32> {
  %idx = stablehlo.constant dense<[[[1], [5], [9]], [[2], [6], [10]], [[3], [7], [11]], [[4], [8], [12]]]> : tensor<4x3x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 2>}> : (tensor<14x2xf32>, tensor<4x3x1xi64>) -> tensor<4x3x2xf32>
  return %g : tensor<4x3x2xf32>
}
// CHECK-LABEL: func.func @linearized_rows(
// CHECK-SAME: %[[X:.+]]: tensor<14x2xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:13, 0:2] : (tensor<14x2xf32>) -> tensor<12x2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<12x2xf32>) -> tensor<3x4x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.transpose %[[V1]], dims = [1, 0, 2] : (tensor<3x4x2xf32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: return %[[V2]]

// Row r and column 2 * a + b of %x over the result's dimensions (r, a, b): %x
// reshaped. The columns are two runs along a, each a box, and one run, and
// one box, once a and b are flattened.
func.func @reshaped_operand(%x: tensor<2x4xf32>) -> tensor<2x2x2xf32> {
  %idx = stablehlo.constant dense<[[[[0, 0], [0, 1]], [[0, 2], [0, 3]]],
                                   [[[1, 0], [1, 1]], [[1, 2], [1, 3]]]]> : tensor<2x2x2x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1>}> : (tensor<2x4xf32>, tensor<2x2x2x2xi64>) -> tensor<2x2x2xf32>
  return %g : tensor<2x2x2xf32>
}
// CHECK-LABEL: func.func @reshaped_operand(
// CHECK-SAME: %[[X:.+]]: tensor<2x4xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.reshape %[[X]] : (tensor<2x4xf32>) -> tensor<2x2x2xf32>
// CHECK-NEXT: return %[[V0]]

// Columns 2, 3, 0, 1 along the result's second dimension and the two rows
// along its third, in order and then reversed along its first. Flattened,
// the first two dimensions are four runs that are boxes, which is preferred
// to the two runs along the first dimension that are each cut in two.
func.func @box_runs_first(%x: tensor<2x4xf32>) -> tensor<2x4x2xf32> {
  %idx = stablehlo.constant dense<[[[[0, 2], [1, 2]], [[0, 3], [1, 3]], [[0, 0], [1, 0]], [[0, 1], [1, 1]]],
                                   [[[1, 2], [0, 2]], [[1, 3], [0, 3]], [[1, 0], [0, 0]], [[1, 1], [0, 1]]]]> : tensor<2x4x2x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1>}> : (tensor<2x4xf32>, tensor<2x4x2x2xi64>) -> tensor<2x4x2xf32>
  return %g : tensor<2x4x2xf32>
}
// CHECK-LABEL: func.func @box_runs_first(
// CHECK-NOT: stablehlo.concatenate
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, dim = 0 : (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<8x2xf32>
// CHECK-NEXT: %[[V0:.+]] = stablehlo.reshape %[[CAT]] : (tensor<8x2xf32>) -> tensor<2x4x2xf32>
// CHECK-NEXT: return %[[V0]]

// The element after row r and column c of level 1 of %x in row-major order,
// over the result's dimensions (r, c): the last column reads the first column
// of the next row, and in its last row the first element of level 2. The
// columns are two runs, and the last one, which is not a box, is two runs
// along the rows.
func.func @linear_shift(%x: tensor<3x4x5xf32>) -> tensor<4x5xf32> {
  %idx = stablehlo.constant dense<[[[1, 0, 1], [1, 0, 2], [1, 0, 3], [1, 0, 4], [1, 1, 0]],
                                   [[1, 1, 1], [1, 1, 2], [1, 1, 3], [1, 1, 4], [1, 2, 0]],
                                   [[1, 2, 1], [1, 2, 2], [1, 2, 3], [1, 2, 4], [1, 3, 0]],
                                   [[1, 3, 1], [1, 3, 2], [1, 3, 3], [1, 3, 4], [2, 0, 0]]]> : tensor<4x5x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x4x5xf32>, tensor<4x5x3xi64>) -> tensor<4x5xf32>
  return %g : tensor<4x5xf32>
}
// CHECK-LABEL: func.func @linear_shift(
// CHECK-SAME: %[[X:.+]]: tensor<3x4x5xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [1:2, 0:4, 1:5] : (tensor<3x4x5xf32>) -> tensor<1x4x4xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<1x4x4xf32>) -> tensor<4x4xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[X]] [1:2, 1:4, 0:1] : (tensor<3x4x5xf32>) -> tensor<1x3x1xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.reshape %[[V2]] : (tensor<1x3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [0] : (tensor<3xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.slice %[[X]] [2:3, 0:1, 0:1] : (tensor<3x4x5xf32>) -> tensor<1x1x1xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.reshape %[[V5]] : (tensor<1x1x1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[V7:.+]] = stablehlo.broadcast_in_dim %[[V6]], dims = [] : (tensor<f32>) -> tensor<1x1xf32>
// CHECK-NEXT: %[[V8:.+]] = stablehlo.concatenate %[[V4]], %[[V7]], dim = 0 : (tensor<3x1xf32>, tensor<1x1xf32>) -> tensor<4x1xf32>
// CHECK-NEXT: %[[V9:.+]] = stablehlo.concatenate %[[V1]], %[[V8]], dim = 1 : (tensor<4x4xf32>, tensor<4x1xf32>) -> tensor<4x5xf32>
// CHECK-NEXT: return %[[V9]]

// The same over three dimensions (l, r, c) of the first block of %x, the last
// element reading the first one of the second block: four boxes, each cut out
// of the run that the one before leaves. The indices are computed.
func.func @linear_shift_three_dims(%x: tensor<2x4x4x4xf32>) -> tensor<4x4x4xf32> {
  %l = stablehlo.iota dim = 0 : tensor<4x4x4x1xi64>
  %r = stablehlo.iota dim = 1 : tensor<4x4x4x1xi64>
  %c = stablehlo.iota dim = 2 : tensor<4x4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x4x4x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<4x4x4x1xi64>
  %c16 = stablehlo.constant dense<16> : tensor<4x4x4x1xi64>
  %c64 = stablehlo.constant dense<64> : tensor<4x4x4x1xi64>
  %l16 = stablehlo.multiply %l, %c16 : tensor<4x4x4x1xi64>
  %r4 = stablehlo.multiply %r, %c4 : tensor<4x4x4x1xi64>
  %lr = stablehlo.add %l16, %r4 : tensor<4x4x4x1xi64>
  %lrc = stablehlo.add %lr, %c : tensor<4x4x4x1xi64>
  %n = stablehlo.add %lrc, %c1 : tensor<4x4x4x1xi64>
  %i3 = stablehlo.remainder %n, %c4 : tensor<4x4x4x1xi64>
  %n4 = stablehlo.divide %n, %c4 : tensor<4x4x4x1xi64>
  %i2 = stablehlo.remainder %n4, %c4 : tensor<4x4x4x1xi64>
  %n16 = stablehlo.divide %n, %c16 : tensor<4x4x4x1xi64>
  %i1 = stablehlo.remainder %n16, %c4 : tensor<4x4x4x1xi64>
  %i0 = stablehlo.divide %n, %c64 : tensor<4x4x4x1xi64>
  %idx = stablehlo.concatenate %i0, %i1, %i2, %i3, dim = 3 : (tensor<4x4x4x1xi64>, tensor<4x4x4x1xi64>, tensor<4x4x4x1xi64>, tensor<4x4x4x1xi64>) -> tensor<4x4x4x4xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2, 3], start_index_map = [0, 1, 2, 3], index_vector_dim = 3>, slice_sizes = array<i64: 1, 1, 1, 1>}> : (tensor<2x4x4x4xf32>, tensor<4x4x4x4xi64>) -> tensor<4x4x4xf32>
  return %g : tensor<4x4x4xf32>
}
// CHECK-LABEL: func.func @linear_shift_three_dims(
// CHECK-SAME: %[[X:.+]]: tensor<2x4x4x4xf32>)
// CHECK-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [0:1, 0:4, 0:4, 1:4] : (tensor<2x4x4x4xf32>) -> tensor<1x4x4x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<1x4x4x3xf32>) -> tensor<4x4x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[X]] [0:1, 0:4, 1:4, 0:1] : (tensor<2x4x4x4xf32>) -> tensor<1x4x3x1xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.reshape %[[V2]] : (tensor<1x4x3x1xf32>) -> tensor<4x3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.broadcast_in_dim %[[V3]], dims = [0, 1] : (tensor<4x3xf32>) -> tensor<4x3x1xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.slice %[[X]] [0:1, 1:4, 0:1, 0:1] : (tensor<2x4x4x4xf32>) -> tensor<1x3x1x1xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.reshape %[[V5]] : (tensor<1x3x1x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V7:.+]] = stablehlo.broadcast_in_dim %[[V6]], dims = [0] : (tensor<3xf32>) -> tensor<3x1x1xf32>
// CHECK-NEXT: %[[V8:.+]] = stablehlo.slice %[[X]] [1:2, 0:1, 0:1, 0:1] : (tensor<2x4x4x4xf32>) -> tensor<1x1x1x1xf32>
// CHECK-NEXT: %[[V9:.+]] = stablehlo.reshape %[[V8]] : (tensor<1x1x1x1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[V10:.+]] = stablehlo.broadcast_in_dim %[[V9]], dims = [] : (tensor<f32>) -> tensor<1x1x1xf32>
// CHECK-NEXT: %[[V11:.+]] = stablehlo.concatenate %[[V7]], %[[V10]], dim = 0 : (tensor<3x1x1xf32>, tensor<1x1x1xf32>) -> tensor<4x1x1xf32>
// CHECK-NEXT: %[[V12:.+]] = stablehlo.concatenate %[[V4]], %[[V11]], dim = 1 : (tensor<4x3x1xf32>, tensor<4x1x1xf32>) -> tensor<4x4x1xf32>
// CHECK-NEXT: %[[V13:.+]] = stablehlo.concatenate %[[V1]], %[[V12]], dim = 2 : (tensor<4x4x3xf32>, tensor<4x4x1xf32>) -> tensor<4x4x4xf32>
// CHECK-NEXT: return %[[V13]]

// A gather of the slots a scatter wrote, in two runs. gather_of_scatter_simplify
// reads it whole as the scatter's updates; split first, it is out of its reach,
// which is why this pattern is listed after it.
func.func @gather_of_scatter(%x: tensor<6xf32>, %u: tensor<6xf32>) -> tensor<6xf32> {
  %idx = stablehlo.constant dense<[[3], [4], [5], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, unique_indices = true}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<6xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<6xf32>
  %g = "stablehlo.gather"(%s, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %g : tensor<6xf32>
}
// CHECK-LABEL: func.func @gather_of_scatter(
// CHECK: %[[S:.+]] = "stablehlo.scatter"(
// CHECK: %[[P0:.+]] = stablehlo.slice %[[S]] [3:6] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[P1:.+]] = stablehlo.slice %[[S]] [0:3] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[P0]], %[[P1]], dim = 0 : (tensor<3xf32>, tensor<3xf32>) -> tensor<6xf32>
// CHECK-NEXT: return %[[CAT]]
// ORDER-LABEL: func.func @gather_of_scatter(
// ORDER-SAME: %[[X:.+]]: tensor<6xf32>, %[[U:.+]]: tensor<6xf32>)
// ORDER-NEXT: return %[[U]]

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

// Indices of more elements than are read.
func.func @negative_large_indices(%x: tensor<70000xf32>) -> tensor<70000xf32> {
  %i = stablehlo.iota dim = 0 : tensor<70000x1xi64>
  %c5 = stablehlo.constant dense<5> : tensor<70000x1xi64>
  %n = stablehlo.constant dense<70000> : tensor<70000x1xi64>
  %shifted = stablehlo.add %i, %c5 : tensor<70000x1xi64>
  %idx = stablehlo.remainder %shifted, %n : tensor<70000x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<70000xf32>, tensor<70000x1xi64>) -> tensor<70000xf32>
  return %g : tensor<70000xf32>
}
// CHECK-LABEL: func.func @negative_large_indices(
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

// Three runs along the columns, of which the last two read a row further down
// and, in their last row, the first row of level 2: each of those is two
// boxes, which with the first run makes five.
func.func @negative_five_boxes(%x: tensor<3x5x9xf32>) -> tensor<4x6xf32> {
  %idx = stablehlo.constant dense<[[[1, 0, 1], [1, 0, 2], [1, 1, 4], [1, 1, 5], [1, 1, 7], [1, 1, 8]],
                                   [[1, 1, 1], [1, 1, 2], [1, 2, 4], [1, 2, 5], [1, 2, 7], [1, 2, 8]],
                                   [[1, 2, 1], [1, 2, 2], [1, 3, 4], [1, 3, 5], [1, 3, 7], [1, 3, 8]],
                                   [[1, 3, 1], [1, 3, 2], [2, 0, 4], [2, 0, 5], [2, 0, 7], [2, 0, 8]]]> : tensor<4x6x3xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 1, 2], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<3x5x9xf32>, tensor<4x6x3xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}
// CHECK-LABEL: func.func @negative_five_boxes(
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

// No index components: the one point of the index grid reads the whole
// operand.
func.func @negative_no_index_components(%x: tensor<3xf32>) -> tensor<1x3xf32> {
  %idx = stablehlo.constant dense<> : tensor<1x0xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], index_vector_dim = 1>, slice_sizes = array<i64: 3>}> : (tensor<3xf32>, tensor<1x0xi64>) -> tensor<1x3xf32>
  return %g : tensor<1x3xf32>
}
// CHECK-LABEL: func.func @negative_no_index_components(
// CHECK: stablehlo.gather

// Sibling gathers sharing one evaluated start-indices value, plus a gather
// referencing a shared index value as both operand and start indices.
func.func @shared_sibling_indices(%x: tensor<6xf32>, %y: tensor<6xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xi64>, tensor<4xi64>) {
  %base = stablehlo.constant dense<[4, 5, 0, 1]> : tensor<4xi64>
  %zero = stablehlo.constant dense<0> : tensor<4xi64>
  %idx = stablehlo.add %base, %zero : tensor<4xi64>
  %g0 = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<6xf32>, tensor<4xi64>) -> tensor<4xf32>
  %g1 = "stablehlo.gather"(%y, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<6xf32>, tensor<4xi64>) -> tensor<4xf32>
  %self_base = stablehlo.constant dense<[2, 3, 0, 1]> : tensor<4xi64>
  %self_idx = stablehlo.add %self_base, %zero : tensor<4xi64>
  %g2 = "stablehlo.gather"(%self_idx, %self_idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
  %g3 = "stablehlo.gather"(%self_base, %self_idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi64>
  return %g0, %g1, %g2, %g3 : tensor<4xf32>, tensor<4xf32>, tensor<4xi64>, tensor<4xi64>
}
// CHECK-LABEL: func.func @shared_sibling_indices(
// CHECK-NOT: stablehlo.gather
// CHECK: return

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

  %f48 = stablehlo.iota dim = 0 : tensor<48xf32>
  %x9 = stablehlo.reshape %f48 : (tensor<48xf32>) -> tensor<8x6xf32>
  %r9 = func.call @strided_rows_wrapped_columns(%x9) : (tensor<8x6xf32>) -> tensor<3x4xf32>
  %e9 = stablehlo.constant dense<[[10.0, 11.0, 6.0, 7.0], [22.0, 23.0, 18.0, 19.0], [34.0, 35.0, 30.0, 31.0]]> : tensor<3x4xf32>
  "check.expect_eq"(%r9, %e9) : (tensor<3x4xf32>, tensor<3x4xf32>) -> ()

  %x10 = stablehlo.iota dim = 0 : tensor<8xf32>
  %r10 = func.call @repeated_indices(%x10) : (tensor<8xf32>) -> tensor<2x4xf32>
  %e10 = stablehlo.constant dense<[[5.0, 6.0, 0.0, 1.0], [5.0, 6.0, 0.0, 1.0]]> : tensor<2x4xf32>
  "check.expect_eq"(%r10, %e10) : (tensor<2x4xf32>, tensor<2x4xf32>) -> ()

  %x11 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<16x2xf32>
  %r11 = func.call @computed_box(%x11) : (tensor<16x2xf32>) -> tensor<6x2xf32>
  %e11 = stablehlo.constant dense<[[6.0, 7.0], [8.0, 9.0], [10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0]]> : tensor<6x2xf32>
  "check.expect_eq"(%r11, %e11) : (tensor<6x2xf32>, tensor<6x2xf32>) -> ()

  %f28 = stablehlo.iota dim = 0 : tensor<28xf32>
  %x12 = stablehlo.reshape %f28 : (tensor<28xf32>) -> tensor<14x2xf32>
  %r12 = func.call @linearized_rows(%x12) : (tensor<14x2xf32>) -> tensor<4x3x2xf32>
  %e12 = stablehlo.constant dense<[[[2.0, 3.0], [10.0, 11.0], [18.0, 19.0]], [[4.0, 5.0], [12.0, 13.0], [20.0, 21.0]],
                                   [[6.0, 7.0], [14.0, 15.0], [22.0, 23.0]], [[8.0, 9.0], [16.0, 17.0], [24.0, 25.0]]]> : tensor<4x3x2xf32>
  "check.expect_eq"(%r12, %e12) : (tensor<4x3x2xf32>, tensor<4x3x2xf32>) -> ()

  %x14 = stablehlo.reshape %f48 : (tensor<48xf32>) -> tensor<6x8xf32>
  %r14 = func.call @row_step_before_run(%x14) : (tensor<6x8xf32>) -> tensor<3x5xf32>
  %e14 = stablehlo.constant dense<[[11.0, 19.0, 20.0, 21.0, 22.0], [19.0, 27.0, 28.0, 29.0, 30.0], [27.0, 35.0, 36.0, 37.0, 38.0]]> : tensor<3x5xf32>
  "check.expect_eq"(%r14, %e14) : (tensor<3x5xf32>, tensor<3x5xf32>) -> ()

  %f60 = stablehlo.iota dim = 0 : tensor<60xf32>
  %x15 = stablehlo.reshape %f60 : (tensor<60xf32>) -> tensor<3x4x5xf32>
  %r15 = func.call @linear_shift(%x15) : (tensor<3x4x5xf32>) -> tensor<4x5xf32>
  %e15 = stablehlo.constant dense<[[21.0, 22.0, 23.0, 24.0, 25.0], [26.0, 27.0, 28.0, 29.0, 30.0], [31.0, 32.0, 33.0, 34.0, 35.0], [36.0, 37.0, 38.0, 39.0, 40.0]]> : tensor<4x5xf32>
  "check.expect_eq"(%r15, %e15) : (tensor<4x5xf32>, tensor<4x5xf32>) -> ()

  %f128 = stablehlo.iota dim = 0 : tensor<128xf32>
  %x16 = stablehlo.reshape %f128 : (tensor<128xf32>) -> tensor<2x4x4x4xf32>
  %r16 = func.call @linear_shift_three_dims(%x16) : (tensor<2x4x4x4xf32>) -> tensor<4x4x4xf32>
  %f64 = stablehlo.iota dim = 0 : tensor<64xf32>
  %one = stablehlo.constant dense<1.0> : tensor<64xf32>
  %n16 = stablehlo.add %f64, %one : tensor<64xf32>
  %e16 = stablehlo.reshape %n16 : (tensor<64xf32>) -> tensor<4x4x4xf32>
  "check.expect_eq"(%r16, %e16) : (tensor<4x4x4xf32>, tensor<4x4x4xf32>) -> ()

  %x17 = stablehlo.reshape %x10 : (tensor<8xf32>) -> tensor<2x4xf32>
  %r17 = func.call @reshaped_operand(%x17) : (tensor<2x4xf32>) -> tensor<2x2x2xf32>
  %e17 = stablehlo.reshape %x10 : (tensor<8xf32>) -> tensor<2x2x2xf32>
  "check.expect_eq"(%r17, %e17) : (tensor<2x2x2xf32>, tensor<2x2x2xf32>) -> ()

  %r18 = func.call @box_runs_first(%x17) : (tensor<2x4xf32>) -> tensor<2x4x2xf32>
  %e18 = stablehlo.constant dense<[[[2.0, 6.0], [3.0, 7.0], [0.0, 4.0], [1.0, 5.0]],
                                   [[6.0, 2.0], [7.0, 3.0], [4.0, 0.0], [5.0, 1.0]]]> : tensor<2x4x2xf32>
  "check.expect_eq"(%r18, %e18) : (tensor<2x4x2xf32>, tensor<2x4x2xf32>) -> ()

  %x13 = stablehlo.iota dim = 0 : tensor<6xf32>
  %u13 = stablehlo.constant dense<[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]> : tensor<6xf32>
  %r13 = func.call @gather_of_scatter(%x13, %u13) : (tensor<6xf32>, tensor<6xf32>) -> tensor<6xf32>
  "check.expect_eq"(%r13, %u13) : (tensor<6xf32>, tensor<6xf32>) -> ()

  %s:4 = func.call @shared_sibling_indices(%x13, %u13) : (tensor<6xf32>, tensor<6xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xi64>, tensor<4xi64>)
  %es0 = stablehlo.constant dense<[4.0, 5.0, 0.0, 1.0]> : tensor<4xf32>
  %es1 = stablehlo.constant dense<[14.0, 15.0, 10.0, 11.0]> : tensor<4xf32>
  %es2 = stablehlo.constant dense<[0, 1, 2, 3]> : tensor<4xi64>
  "check.expect_eq"(%s#0, %es0) : (tensor<4xf32>, tensor<4xf32>) -> ()
  "check.expect_eq"(%s#1, %es1) : (tensor<4xf32>, tensor<4xf32>) -> ()
  "check.expect_eq"(%s#2, %es2) : (tensor<4xi64>, tensor<4xi64>) -> ()
  "check.expect_eq"(%s#3, %es2) : (tensor<4xi64>, tensor<4xi64>) -> ()
  return
}
