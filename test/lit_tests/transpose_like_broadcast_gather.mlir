// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_like_broadcast_gather" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_like_broadcast_gather;slice_gather;gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=FOLD
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=transpose_like_broadcast_gather;slice_gather;gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// A broadcast_in_dim that only permutes the dimensions of a gather and inserts
// unit dimensions becomes the gather at the start indices broadcast the same
// way, with the index vector last, whenever offset dimensions stay in order.

func.func @permute_and_insert(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, indices_are_sorted = true, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b : tensor<4x1x3xf32>
}
// CHECK-LABEL: func.func @permute_and_insert(
// CHECK-SAME: %[[X:.+]]: tensor<5x6xf32>, %[[IDX:.+]]: tensor<3x4x2xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [2, 0, 3] : (tensor<3x4x2xi64>) -> tensor<4x1x3x2xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<4x1x3x2xi64>) -> tensor<4x1x3xf32>
// CHECK-NEXT: return %[[G]]

// The index vectors lie along the middle dimension of the start indices.
func.func @index_vector_middle(%x: tensor<5x6xf32>, %idx: tensor<3x2x4xi64>) -> tensor<4x3x1xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x2x4xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [1, 0] : (tensor<3x4xf32>) -> tensor<4x3x1xf32>
  return %b : tensor<4x3x1xf32>
}
// CHECK-LABEL: func.func @index_vector_middle(
// CHECK-SAME: %[[X:.+]]: tensor<5x6xf32>, %[[IDX:.+]]: tensor<3x2x4xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [1, 3, 0] : (tensor<3x2x4xi64>) -> tensor<4x3x1x2xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<4x3x1x2xi64>) -> tensor<4x3x1xf32>
// CHECK-NEXT: return %[[G]]

// Index vectors of one component, without a dimension of their own.
func.func @scalar_indices(%x: tensor<8xf32>, %idx: tensor<3x4xi64>) -> tensor<1x4x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<3x4xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 1] : (tensor<3x4xf32>) -> tensor<1x4x3xf32>
  return %b : tensor<1x4x3xf32>
}
// CHECK-LABEL: func.func @scalar_indices(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>, %[[IDX:.+]]: tensor<3x4xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [2, 1] : (tensor<3x4xi64>) -> tensor<1x4x3xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<1x4x3xi64>) -> tensor<1x4x3xf32>
// CHECK-NEXT: return %[[G]]

// A single offset dimension moves to its broadcast position while the inserted
// unit dimension becomes a new batch dimension on start_indices.
func.func @offset_dim_in_order(%x: tensor<5x6xf32>, %idx: tensor<3x1xi64>) -> tensor<6x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 6>}> : (tensor<5x6xf32>, tensor<3x1xi64>) -> tensor<3x6xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x6xf32>) -> tensor<6x1x3xf32>
  return %b : tensor<6x1x3xf32>
}
// CHECK-LABEL: func.func @offset_dim_in_order(
// CHECK-SAME: %[[X:.+]]: tensor<5x6xf32>, %[[IDX:.+]]: tensor<3x1xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [1, 2] : (tensor<3x1xi64>) -> tensor<1x3x1xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 6>}> : (tensor<5x6xf32>, tensor<1x3x1xi64>) -> tensor<6x1x3xf32>
// CHECK-NEXT: return %[[G]]

// Multiple offset dimensions that remain in ascending order (including one
// before a batch dimension) are remapped.
func.func @two_offset_dims_in_order(%x: tensor<3x2x3xf32>, %idx: tensor<2x1xi64>) -> tensor<2x1x3x2xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2, 3>}> : (tensor<3x2x3xf32>, tensor<2x1xi64>) -> tensor<2x2x3xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [0, 3, 2] : (tensor<2x2x3xf32>) -> tensor<2x1x3x2xf32>
  return %b : tensor<2x1x3x2xf32>
}
// CHECK-LABEL: func.func @two_offset_dims_in_order(
// CHECK-SAME: %[[X:.+]]: tensor<3x2x3xf32>, %[[IDX:.+]]: tensor<2x1xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [1, 2] : (tensor<2x1xi64>) -> tensor<1x2x1xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2, 3>}> : (tensor<3x2x3xf32>, tensor<1x2x1xi64>) -> tensor<2x1x3x2xf32>
// CHECK-NEXT: return %[[G]]

// A batching dimension follows its start_indices dimension through the broadcast.
func.func @batching_dim(%x: tensor<3x6xf32>, %idx: tensor<3x2x1xi64>) -> tensor<2x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<3x6xf32>, tensor<3x2x1xi64>) -> tensor<3x2xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x2xf32>) -> tensor<2x1x3xf32>
  return %b : tensor<2x1x3xf32>
}
// CHECK-LABEL: func.func @batching_dim(
// CHECK-SAME: %[[X:.+]]: tensor<3x6xf32>, %[[IDX:.+]]: tensor<3x2x1xi64>)
// CHECK-NEXT: %[[B:.+]] = stablehlo.broadcast_in_dim %[[IDX]], dims = [2, 0, 3] : (tensor<3x2x1xi64>) -> tensor<2x1x3x1xi64>
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"(%[[X]], %[[B]]) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [2], start_index_map = [1], index_vector_dim = 3>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<3x6xf32>, tensor<2x1x3x1xi64>) -> tensor<2x1x3xf32>
// CHECK-NEXT: return %[[G]]

// Rows 2 + k and columns 6, 7, 0, 1 of %x over the gather's dimensions (n, k).
// Row 4, for k = 2, is past the end, so the gather is no run of boxes until
// the slice of its broadcast, which drops k = 2, is a slice of its start
// indices.
func.func @sliced_rows(%x: tensor<4x8xf32>) -> tensor<2x1x4xf32> {
  %k = stablehlo.iota dim = 1 : tensor<4x3x1xi64>
  %two = stablehlo.constant dense<2> : tensor<4x3x1xi64>
  %row = stablehlo.add %k, %two : tensor<4x3x1xi64>
  %col = stablehlo.constant dense<[[[6], [6], [6]], [[7], [7], [7]], [[0], [0], [0]], [[1], [1], [1]]]> : tensor<4x3x1xi64>
  %idx = stablehlo.concatenate %row, %col, dim = 2 : (tensor<4x3x1xi64>, tensor<4x3x1xi64>) -> tensor<4x3x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<4x8xf32>, tensor<4x3x2xi64>) -> tensor<4x3xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<4x3xf32>) -> tensor<3x1x4xf32>
  %s = stablehlo.slice %b [0:2, 0:1, 0:4] : (tensor<3x1x4xf32>) -> tensor<2x1x4xf32>
  return %s : tensor<2x1x4xf32>
}
// FOLD-LABEL: func.func @sliced_rows(
// FOLD-SAME: %[[X:.+]]: tensor<4x8xf32>)
// FOLD-NEXT: %[[V0:.+]] = stablehlo.slice %[[X]] [2:4, 6:8] : (tensor<4x8xf32>) -> tensor<2x2xf32>
// FOLD-NEXT: %[[V1:.+]] = stablehlo.broadcast_in_dim %[[V0]], dims = [0, 2] : (tensor<2x2xf32>) -> tensor<2x1x2xf32>
// FOLD-NEXT: %[[V2:.+]] = stablehlo.slice %[[X]] [2:4, 0:2] : (tensor<4x8xf32>) -> tensor<2x2xf32>
// FOLD-NEXT: %[[V3:.+]] = stablehlo.broadcast_in_dim %[[V2]], dims = [0, 2] : (tensor<2x2xf32>) -> tensor<2x1x2xf32>
// FOLD-NEXT: %[[V4:.+]] = stablehlo.concatenate %[[V1]], %[[V3]], dim = 2 : (tensor<2x1x2xf32>, tensor<2x1x2xf32>) -> tensor<2x1x4xf32>
// FOLD-NEXT: return %[[V4]]

// The broadcasts below are left alone.

// The gather has another user.
func.func @negative_two_users(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> (tensor<4x1x3xf32>, tensor<3x4xf32>) {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b, %g : tensor<4x1x3xf32>, tensor<3x4xf32>
}
// CHECK-LABEL: func.func @negative_two_users(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// The gather is outside the loop that its broadcast is in: moved into the
// loop it would be read at every iteration.
func.func @negative_other_block(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>, %init: tensor<4x1x3xf32>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %zero = stablehlo.constant dense<0> : tensor<i64>
  %one = stablehlo.constant dense<1> : tensor<i64>
  %n = stablehlo.constant dense<10> : tensor<i64>
  %i, %acc = stablehlo.while(%iter = %zero, %sum = %init) : tensor<i64>, tensor<4x1x3xf32>
  cond {
    %more = stablehlo.compare LT, %iter, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %more : tensor<i1>
  } do {
    %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
    %next_sum = stablehlo.add %sum, %b : tensor<4x1x3xf32>
    %next = stablehlo.add %iter, %one : tensor<i64>
    stablehlo.return %next, %next_sum : tensor<i64>, tensor<4x1x3xf32>
  }
  return %acc : tensor<4x1x3xf32>
}
// CHECK-LABEL: func.func @negative_other_block(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK: stablehlo.while
// CHECK: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// The start indices have a dynamic shape, which a broadcast_in_dim cannot
// produce.
func.func @negative_dynamic_indices(%x: tensor<5x6xf32>, %idx: tensor<3x4x?xi64>) -> tensor<4x1x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x4x?xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x1x3xf32>
  return %b : tensor<4x1x3xf32>
}
// CHECK-LABEL: func.func @negative_dynamic_indices(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// The broadcast swaps two offset dimensions, which gather cannot express.
func.func @negative_reordered_offset_dims(%x: tensor<3x2x3xf32>, %idx: tensor<4x1xi64>) -> tensor<3x1x2x4xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2, 3>}> : (tensor<3x2x3xf32>, tensor<4x1xi64>) -> tensor<4x2x3xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [3, 2, 0] : (tensor<4x2x3xf32>) -> tensor<3x1x2x4xf32>
  return %b : tensor<3x1x2x4xf32>
}
// CHECK-LABEL: func.func @negative_reordered_offset_dims(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [3, 2, 0]

// The broadcast repeats the gather along a new dimension of two.
func.func @negative_repeating_broadcast(%x: tensor<5x6xf32>, %idx: tensor<3x4x2xi64>) -> tensor<4x2x3xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<3x4xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<3x4xf32>) -> tensor<4x2x3xf32>
  return %b : tensor<4x2x3xf32>
}
// CHECK-LABEL: func.func @negative_repeating_broadcast(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// Zero-extent broadcast expanding a unit offset dimension would mismatch slice_sizes.
func.func @negative_zero_extent_expanding_offset(%x: tensor<5x6xf32>, %idx: tensor<0x1xi64>) -> tensor<5x1x0xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1>}> : (tensor<5x6xf32>, tensor<0x1xi64>) -> tensor<0x1xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<0x1xf32>) -> tensor<5x1x0xf32>
  return %b : tensor<5x1x0xf32>
}
// CHECK-LABEL: func.func @negative_zero_extent_expanding_offset(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// Zero-extent broadcast expanding a unit batching dimension would mismatch operand_batching_dims.
func.func @negative_zero_extent_expanding_batching(%x: tensor<1x6xf32>, %idx: tensor<1x0x1xi64>) -> tensor<0x1x5xf32> {
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>}> : (tensor<1x6xf32>, tensor<1x0x1xi64>) -> tensor<1x0xf32>
  %b = stablehlo.broadcast_in_dim %g, dims = [2, 0] : (tensor<1x0xf32>) -> tensor<0x1x5xf32>
  return %b : tensor<0x1x5xf32>
}
// CHECK-LABEL: func.func @negative_zero_extent_expanding_batching(
// CHECK: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: stablehlo.broadcast_in_dim %[[G]], dims = [2, 0]

// %x holds 0, 1, 2, ... in row-major order.
func.func @main() {
  %f30 = stablehlo.iota dim = 0 : tensor<30xf32>
  %x0 = stablehlo.reshape %f30 : (tensor<30xf32>) -> tensor<5x6xf32>
  %idx0 = stablehlo.constant dense<[[[0, 0], [0, 1], [0, 2], [0, 3]],
                                    [[1, 5], [1, 4], [1, 3], [1, 2]],
                                    [[4, 1], [3, 1], [2, 1], [1, 1]]]> : tensor<3x4x2xi64>
  %r0 = func.call @permute_and_insert(%x0, %idx0) : (tensor<5x6xf32>, tensor<3x4x2xi64>) -> tensor<4x1x3xf32>
  %e0 = stablehlo.constant dense<[[[0.0, 11.0, 25.0]], [[1.0, 10.0, 19.0]], [[2.0, 9.0, 13.0]], [[3.0, 8.0, 7.0]]]> : tensor<4x1x3xf32>
  "check.expect_eq"(%r0, %e0) : (tensor<4x1x3xf32>, tensor<4x1x3xf32>) -> ()

  %idx1 = stablehlo.constant dense<[[[0, 0, 0, 0], [0, 1, 2, 3]],
                                    [[1, 1, 1, 1], [5, 4, 3, 2]],
                                    [[4, 3, 2, 1], [1, 1, 1, 1]]]> : tensor<3x2x4xi64>
  %r1 = func.call @index_vector_middle(%x0, %idx1) : (tensor<5x6xf32>, tensor<3x2x4xi64>) -> tensor<4x3x1xf32>
  %e1 = stablehlo.constant dense<[[[0.0], [11.0], [25.0]], [[1.0], [10.0], [19.0]], [[2.0], [9.0], [13.0]], [[3.0], [8.0], [7.0]]]> : tensor<4x3x1xf32>
  "check.expect_eq"(%r1, %e1) : (tensor<4x3x1xf32>, tensor<4x3x1xf32>) -> ()

  %x2 = stablehlo.iota dim = 0 : tensor<8xf32>
  %idx2 = stablehlo.constant dense<[[0, 1, 2, 3], [7, 6, 5, 4], [2, 2, 5, 5]]> : tensor<3x4xi64>
  %r2 = func.call @scalar_indices(%x2, %idx2) : (tensor<8xf32>, tensor<3x4xi64>) -> tensor<1x4x3xf32>
  %e2 = stablehlo.constant dense<[[[0.0, 7.0, 2.0], [1.0, 6.0, 2.0], [2.0, 5.0, 5.0], [3.0, 4.0, 5.0]]]> : tensor<1x4x3xf32>
  "check.expect_eq"(%r2, %e2) : (tensor<1x4x3xf32>, tensor<1x4x3xf32>) -> ()

  %idx_off = stablehlo.constant dense<[[4], [1], [2]]> : tensor<3x1xi64>
  %r_off = func.call @offset_dim_in_order(%x0, %idx_off) : (tensor<5x6xf32>, tensor<3x1xi64>) -> tensor<6x1x3xf32>
  %e_off = stablehlo.constant dense<[[[24.0, 6.0, 12.0]], [[25.0, 7.0, 13.0]], [[26.0, 8.0, 14.0]], [[27.0, 9.0, 15.0]], [[28.0, 10.0, 16.0]], [[29.0, 11.0, 17.0]]]> : tensor<6x1x3xf32>
  "check.expect_eq"(%r_off, %e_off) : (tensor<6x1x3xf32>, tensor<6x1x3xf32>) -> ()

  %f18 = stablehlo.iota dim = 0 : tensor<18xf32>
  %x_two = stablehlo.reshape %f18 : (tensor<18xf32>) -> tensor<3x2x3xf32>
  %idx_two = stablehlo.constant dense<[[2], [0]]> : tensor<2x1xi64>
  %r_two = func.call @two_offset_dims_in_order(%x_two, %idx_two) : (tensor<3x2x3xf32>, tensor<2x1xi64>) -> tensor<2x1x3x2xf32>
  %e_two = stablehlo.constant dense<[[[[12.0, 0.0], [13.0, 1.0], [14.0, 2.0]]], [[[15.0, 3.0], [16.0, 4.0], [17.0, 5.0]]]]> : tensor<2x1x3x2xf32>
  "check.expect_eq"(%r_two, %e_two) : (tensor<2x1x3x2xf32>, tensor<2x1x3x2xf32>) -> ()

  %x_batch = stablehlo.reshape %f18 : (tensor<18xf32>) -> tensor<3x6xf32>
  %idx_batch = stablehlo.constant dense<[[[5], [1]], [[2], [0]], [[4], [3]]]> : tensor<3x2x1xi64>
  %r_batch = func.call @batching_dim(%x_batch, %idx_batch) : (tensor<3x6xf32>, tensor<3x2x1xi64>) -> tensor<2x1x3xf32>
  %e_batch = stablehlo.constant dense<[[[5.0, 8.0, 16.0]], [[1.0, 6.0, 15.0]]]> : tensor<2x1x3xf32>
  "check.expect_eq"(%r_batch, %e_batch) : (tensor<2x1x3xf32>, tensor<2x1x3xf32>) -> ()

  %f32 = stablehlo.iota dim = 0 : tensor<32xf32>
  %x3 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<4x8xf32>
  %r3 = func.call @sliced_rows(%x3) : (tensor<4x8xf32>) -> tensor<2x1x4xf32>
  %e3 = stablehlo.constant dense<[[[22.0, 23.0, 16.0, 17.0]], [[30.0, 31.0, 24.0, 25.0]]]> : tensor<2x1x4xf32>
  "check.expect_eq"(%r3, %e3) : (tensor<2x1x4xf32>, tensor<2x1x4xf32>) -> ()
  return
}
