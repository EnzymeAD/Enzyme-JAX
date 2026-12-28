// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_index_runs_to_dynamic_update_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_of_gather_identity;scatter_of_scatter_simplify;scatter_index_runs_to_dynamic_update_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=ORDER
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=split_complex_scatter;scatter_index_runs_to_dynamic_update_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=COMPLEX
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_index_runs_to_dynamic_update_slices" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// Scatters that set elements of their input at constant indices, which write
// the input in a few runs, each a box, become a dynamic_update_slice of each
// box, in the layout of the input.

// Level min(k, 3), row i and column j of %x over the dimensions (i, j, k) of
// the updates: the clamp writes level 3 twice, which makes it a run of its
// own, written last. The indices are computed.
func.func @clamped_level(%x: tensor<4x3x2xf32>, %u: tensor<3x2x5xf32>) -> tensor<4x3x2xf32> {
  %k = stablehlo.iota dim = 2 : tensor<3x2x5x1xi64>
  %last = stablehlo.constant dense<3> : tensor<3x2x5x1xi64>
  %level = stablehlo.minimum %k, %last : tensor<3x2x5x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<3x2x5x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x2x5x1xi64>
  %idx = stablehlo.concatenate %level, %i, %j, dim = 3 : (tensor<3x2x5x1xi64>, tensor<3x2x5x1xi64>, tensor<3x2x5x1xi64>) -> tensor<3x2x5x3xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 3>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x3x2xf32>, tensor<3x2x5x3xi64>, tensor<3x2x5xf32>) -> tensor<4x3x2xf32>
  return %s : tensor<4x3x2xf32>
}
// CHECK-LABEL: func.func @clamped_level(
// CHECK-SAME: %[[X:.+]]: tensor<4x3x2xf32>, %[[U:.+]]: tensor<3x2x5xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3, 0:2, 0:4] : (tensor<3x2x5xf32>) -> tensor<3x2x4xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.transpose %[[V0]], dims = [2, 0, 1] : (tensor<3x2x4xf32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C0]], %[[C0]], %[[C0]] : (tensor<4x3x2xf32>, tensor<4x3x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [0:3, 0:2, 4:5] : (tensor<3x2x5xf32>) -> tensor<3x2x1xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reshape %[[V3]] : (tensor<3x2x1xf32>) -> tensor<1x3x2xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C3]], %[[C0]], %[[C0]] : (tensor<4x3x2xf32>, tensor<1x3x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: return %[[V5]]

// Clamped along dim 0: the second run's slice is already 1x3x2 and needs
// neither a transpose nor a reshape.
func.func @clamped_leading_dim(%x: tensor<4x3x2xf32>, %u: tensor<5x3x2xf32>) -> tensor<4x3x2xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5x3x2x1xi64>
  %last = stablehlo.constant dense<3> : tensor<5x3x2x1xi64>
  %level = stablehlo.minimum %k, %last : tensor<5x3x2x1xi64>
  %i = stablehlo.iota dim = 1 : tensor<5x3x2x1xi64>
  %j = stablehlo.iota dim = 2 : tensor<5x3x2x1xi64>
  %idx = stablehlo.concatenate %level, %i, %j, dim = 3 : (tensor<5x3x2x1xi64>, tensor<5x3x2x1xi64>, tensor<5x3x2x1xi64>) -> tensor<5x3x2x3xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 3>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x3x2xf32>, tensor<5x3x2x3xi64>, tensor<5x3x2xf32>) -> tensor<4x3x2xf32>
  return %s : tensor<4x3x2xf32>
}
// CHECK-LABEL: func.func @clamped_leading_dim(
// CHECK-SAME: %[[X:.+]]: tensor<4x3x2xf32>, %[[U:.+]]: tensor<5x3x2xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:4, 0:3, 0:2] : (tensor<5x3x2xf32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V0]], %[[C0]], %[[C0]], %[[C0]] : (tensor<4x3x2xf32>, tensor<4x3x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[U]] [4:5, 0:3, 0:2] : (tensor<5x3x2xf32>) -> tensor<1x3x2xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.dynamic_update_slice %[[V1]], %[[V2]], %[[C3]], %[[C0]], %[[C0]] : (tensor<4x3x2xf32>, tensor<1x3x2xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x3x2xf32>
// CHECK-NEXT: return %[[V3]]

// Elements 5, 6, 7 and then 0, 1, 2.
func.func @wrapped(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @wrapped(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>, %[[U:.+]]: tensor<6xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V0]], %[[C5]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.slice %[[U]] [3:6] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.dynamic_update_slice %[[V1]], %[[V2]], %[[C0]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[V3]]

// Elements 2, 1, 0 and then 7, 6, 5: each run is written in reverse.
func.func @reversed_runs(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[2], [1], [0], [7], [6], [5]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @reversed_runs(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>, %[[U:.+]]: tensor<6xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reverse %[[V0]], dims = [0] : tensor<3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C0]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [3:6] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reverse %[[V3]], dims = [0] : tensor<3xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C5]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[V5]]

// Both dimensions reversed with unsorted scatter_dims_to_operand_dims = [1, 0]:
// reverse dims are emitted in canonical sorted order [0, 1].
func.func @reversed_two_dims_sorted(%x: tensor<4x5xf32>, %u: tensor<2x3xf32>) -> tensor<4x5xf32> {
  %idx = stablehlo.constant dense<[[[4, 2], [3, 2], [2, 2]],
                                   [[4, 1], [3, 1], [2, 1]]]> : tensor<2x3x2xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [1, 0], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x5xf32>, tensor<2x3x2xi64>, tensor<2x3xf32>) -> tensor<4x5xf32>
  return %s : tensor<4x5xf32>
}
// CHECK-LABEL: func.func @reversed_two_dims_sorted(
// CHECK-SAME: %[[X:.+]]: tensor<4x5xf32>, %[[U:.+]]: tensor<2x3xf32>)
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.reverse %[[U]], dims = [0, 1] : tensor<2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V0]], %[[C1]], %[[C2]] : (tensor<4x5xf32>, tensor<2x3xf32>, tensor<i32>, tensor<i32>) -> tensor<4x5xf32>
// CHECK-NEXT: return %[[V1]]

// One box: level 2, rows 1 and 2 along the second dimension of the updates
// and columns 5, 4, 3 along their first.
func.func @one_box(%x: tensor<4x5x6xf32>, %u: tensor<3x2xf32>) -> tensor<4x5x6xf32> {
  %idx = stablehlo.constant dense<[[[2, 1, 5], [2, 2, 5]],
                                   [[2, 1, 4], [2, 2, 4]],
                                   [[2, 1, 3], [2, 2, 3]]]> : tensor<3x2x3xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x5x6xf32>, tensor<3x2x3xi64>, tensor<3x2xf32>) -> tensor<4x5x6xf32>
  return %s : tensor<4x5x6xf32>
}
// CHECK-LABEL: func.func @one_box(
// CHECK-SAME: %[[X:.+]]: tensor<4x5x6xf32>, %[[U:.+]]: tensor<3x2xf32>)
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-DAG: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.transpose %[[U]], dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<2x3xf32>) -> tensor<1x2x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.reverse %[[V1]], dims = [2] : tensor<1x2x3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V2]], %[[C2]], %[[C1]], %[[C3]] : (tensor<4x5x6xf32>, tensor<1x2x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x5x6xf32>
// CHECK-NEXT: return %[[V3]]

// Same-rank transpose with a leading unit dimension: places the unit dim in
// the constant input slot directly, needing no trailing reshape.
func.func @same_rank_transpose_unit_dim(%x: tensor<4x2x3xf32>, %u: tensor<1x3x2xf32>) -> tensor<4x2x3xf32> {
  %idx = stablehlo.constant dense<[[[[2, 0, 0], [2, 1, 0]],
                                    [[2, 0, 1], [2, 1, 1]],
                                    [[2, 0, 2], [2, 1, 2]]]]> : tensor<1x3x2x3xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1, 2], scatter_dims_to_operand_dims = [0, 1, 2], index_vector_dim = 3>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x2x3xf32>, tensor<1x3x2x3xi64>, tensor<1x3x2xf32>) -> tensor<4x2x3xf32>
  return %s : tensor<4x2x3xf32>
}
// CHECK-LABEL: func.func @same_rank_transpose_unit_dim(
// CHECK-SAME: %[[X:.+]]: tensor<4x2x3xf32>, %[[U:.+]]: tensor<1x3x2xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.transpose %[[U]], dims = [0, 2, 1] : (tensor<1x3x2xf32>) -> tensor<1x2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V0]], %[[C2]], %[[C0]], %[[C0]] : (tensor<4x2x3xf32>, tensor<1x2x3xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<4x2x3xf32>
// CHECK-NEXT: return %[[V1]]

// Columns 5, 6, 7 and then 0, 1 of the first row: the row, which no component
// of the indices names, is row 0.
func.func @first_row(%x: tensor<3x8xf32>, %u: tensor<5xf32>) -> tensor<3x8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1]]> : tensor<5x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<3x8xf32>, tensor<5x1xi64>, tensor<5xf32>) -> tensor<3x8xf32>
  return %s : tensor<3x8xf32>
}
// CHECK-LABEL: func.func @first_row(
// CHECK-SAME: %[[X:.+]]: tensor<3x8xf32>, %[[U:.+]]: tensor<5xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3] : (tensor<5xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C0]], %[[C5]] : (tensor<3x8xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [3:5] : (tensor<5xf32>) -> tensor<2xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reshape %[[V3]] : (tensor<2xf32>) -> tensor<1x2xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C0]], %[[C0]] : (tensor<3x8xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<3x8xf32>
// CHECK-NEXT: return %[[V5]]

// Row 3 and columns 5, 6, 7 and then 0, 1, 2. The index vectors lie along
// the first dimension of the indices, which are unsigned, the column first.
func.func @leading_index_vector(%x: tensor<4x8xf32>, %u: tensor<6xf32>) -> tensor<4x8xf32> {
  %idx = stablehlo.constant dense<[[5, 6, 7, 0, 1, 2], [3, 3, 3, 3, 3, 3]]> : tensor<2x6xui8>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [1, 0], index_vector_dim = 0>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x8xf32>, tensor<2x6xui8>, tensor<6xf32>) -> tensor<4x8xf32>
  return %s : tensor<4x8xf32>
}
// CHECK-LABEL: func.func @leading_index_vector(
// CHECK-SAME: %[[X:.+]]: tensor<4x8xf32>, %[[U:.+]]: tensor<6xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C3]], %[[C5]] : (tensor<4x8xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [3:6] : (tensor<6xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reshape %[[V3]] : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C3]], %[[C0]] : (tensor<4x8xf32>, tensor<1x3xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
// CHECK-NEXT: return %[[V5]]

// Elements 7, 6, 5 along the first column of the updates and 0, 1, 2 along
// the second: each column is a run of one position. The indices have no
// dimension for their one component.
func.func @implicit_index_vector(%x: tensor<8xf32>, %u: tensor<3x2xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[7, 0], [6, 1], [5, 2]]> : tensor<3x2xi32>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<3x2xi32>, tensor<3x2xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @implicit_index_vector(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>, %[[U:.+]]: tensor<3x2xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3, 0:1] : (tensor<3x2xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.reverse %[[V1]], dims = [0] : tensor<3xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V2]], %[[C5]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.slice %[[U]] [0:3, 1:2] : (tensor<3x2xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.reshape %[[V4]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V6:.+]] = stablehlo.dynamic_update_slice %[[V3]], %[[V5]], %[[C0]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[V6]]

// Element i + j over the dimensions (i, j) of the updates: the three rows
// are boxes and so are the two columns, which are fewer.
func.func @fewest_boxes(%x: tensor<8xf32>, %u: tensor<3x2xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[[0], [1]], [[1], [2]], [[2], [3]]]> : tensor<3x2x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<3x2x1xi64>, tensor<3x2xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @fewest_boxes(
// CHECK-SAME: %[[X:.+]]: tensor<8xf32>, %[[U:.+]]: tensor<3x2xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:3, 0:1] : (tensor<3x2xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.reshape %[[V0]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C0]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [0:3, 1:2] : (tensor<3x2xf32>) -> tensor<3x1xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.reshape %[[V3]] : (tensor<3x1xf32>) -> tensor<3xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C1]] : (tensor<8xf32>, tensor<3xf32>, tensor<i32>) -> tensor<8xf32>
// CHECK-NEXT: return %[[V5]]

// Four runs, as many as the rewrite splits into.
func.func @four_runs(%x: tensor<8xf32>, %u: tensor<8xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[6], [7], [0], [1], [4], [5], [2], [3]]> : tensor<8x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<8x1xi64>, tensor<8xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @four_runs(
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice
// CHECK: stablehlo.dynamic_update_slice
// CHECK: stablehlo.dynamic_update_slice
// CHECK: %[[LAST:.+]] = stablehlo.dynamic_update_slice
// CHECK-NEXT: return %[[LAST]]

// An unindexed update window (partial along input dim 1) transposed relative
// to the scatter dim.
func.func @unindexed_update_window(%x: tensor<8x4xf32>, %u: tensor<2x6xf32>) -> tensor<8x4xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [0], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x4xf32>, tensor<6x1xi64>, tensor<2x6xf32>) -> tensor<8x4xf32>
  return %s : tensor<8x4xf32>
}
// CHECK-LABEL: func.func @unindexed_update_window(
// CHECK-SAME: %[[X:.+]]: tensor<8x4xf32>, %[[U:.+]]: tensor<2x6xf32>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C5:.+]] = stablehlo.constant dense<5> : tensor<i32>
// CHECK: %[[V0:.+]] = stablehlo.slice %[[U]] [0:2, 0:3] : (tensor<2x6xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V1:.+]] = stablehlo.transpose %[[V0]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V2:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[V1]], %[[C5]], %[[C0]] : (tensor<8x4xf32>, tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
// CHECK-NEXT: %[[V3:.+]] = stablehlo.slice %[[U]] [0:2, 3:6] : (tensor<2x6xf32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[V4:.+]] = stablehlo.transpose %[[V3]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-NEXT: %[[V5:.+]] = stablehlo.dynamic_update_slice %[[V2]], %[[V4]], %[[C0]], %[[C0]] : (tensor<8x4xf32>, tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x4xf32>
// CHECK-NEXT: return %[[V5]]

// Complex scatter: split_complex_scatter appends an unindexed trailing
// real/imag update window dim, which this pattern rewrites into DUS ops.
func.func @complex_runs(%x: tensor<8xcomplex<f32>>, %u: tensor<6xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<complex<f32>>, %b: tensor<complex<f32>>):
    stablehlo.return %b : tensor<complex<f32>>
  }) : (tensor<8xcomplex<f32>>, tensor<6x1xi64>, tensor<6xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %s : tensor<8xcomplex<f32>>
}
// COMPLEX-LABEL: func.func @complex_runs(
// COMPLEX-NOT: stablehlo.scatter
// COMPLEX: stablehlo.dynamic_update_slice
// COMPLEX: stablehlo.dynamic_update_slice
// COMPLEX: stablehlo.complex

// Pattern ordering: scatter_of_gather_identity and scatter_of_scatter_simplify
// run before this pattern when listed first, folding whole scatters before
// they are split into runs.
func.func @order_scatter_of_gather(%x: tensor<8xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  %s = "stablehlo.scatter"(%x, %idx, %g) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// ORDER-LABEL: func.func @order_scatter_of_gather(
// ORDER-SAME: %[[X:.+]]: tensor<8xf32>)
// ORDER-NEXT: return %[[X]]

func.func @order_scatter_of_scatter(%x: tensor<8xf32>, %u1: tensor<6xf32>, %u2: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s1 = "stablehlo.scatter"(%x, %idx, %u1) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  %s2 = "stablehlo.scatter"(%s1, %idx, %u2) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s2 : tensor<8xf32>
}
// ORDER-LABEL: func.func @order_scatter_of_scatter(
// ORDER-SAME: %[[X:.+]]: tensor<8xf32>, %[[U1:.+]]: tensor<6xf32>, %[[U2:.+]]: tensor<6xf32>)
// ORDER-NOT: %[[U1]]
// ORDER: stablehlo.dynamic_update_slice %[[X]]
// ORDER: %[[LAST:.+]] = stablehlo.dynamic_update_slice
// ORDER-NEXT: return %[[LAST]]

// The scatters below are left alone.

// An update computation that does not set the element.
func.func @negative_add_body(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %sum = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %sum : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_add_body(
// CHECK: stablehlo.scatter

// Indices that are not constant.
func.func @negative_dynamic_indices(%x: tensor<8xf32>, %idx: tensor<6x1xi64>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_dynamic_indices(
// CHECK: stablehlo.scatter

// The index 8 is past the end: the scatter drops its update, which a
// dynamic_update_slice would write at 7.
func.func @negative_index_past_end(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[6], [7], [8], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_index_past_end(
// CHECK: stablehlo.scatter

// The index -1 is before the start: the scatter drops its update, which a
// dynamic_update_slice would write at 0.
func.func @negative_index_before_start(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[-1], [0], [1], [5], [6], [7]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_index_before_start(
// CHECK: stablehlo.scatter

// Indices of more elements than are read.
func.func @negative_large_indices(%x: tensor<70000xf32>, %u: tensor<70000xf32>) -> tensor<70000xf32> {
  %i = stablehlo.iota dim = 0 : tensor<70000x1xi64>
  %c5 = stablehlo.constant dense<5> : tensor<70000x1xi64>
  %n = stablehlo.constant dense<70000> : tensor<70000x1xi64>
  %shifted = stablehlo.add %i, %c5 : tensor<70000x1xi64>
  %idx = stablehlo.remainder %shifted, %n : tensor<70000x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<70000xf32>, tensor<70000x1xi64>, tensor<70000xf32>) -> tensor<70000xf32>
  return %s : tensor<70000xf32>
}
// CHECK-LABEL: func.func @negative_large_indices(
// CHECK: stablehlo.scatter

// An input without elements along the row, which no index component names:
// no update lands in it.
func.func @negative_empty_input(%x: tensor<0x8xf32>, %u: tensor<5xf32>) -> tensor<0x8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1]]> : tensor<5x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [1], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<0x8xf32>, tensor<5x1xi64>, tensor<5xf32>) -> tensor<0x8xf32>
  return %s : tensor<0x8xf32>
}
// CHECK-LABEL: func.func @negative_empty_input(
// CHECK: stablehlo.scatter

// An update window of size 0: updates have no elements.
func.func @negative_empty_updates(%x: tensor<8x3xf32>, %u: tensor<6x0xf32>) -> tensor<8x3xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [3], [4], [5]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x3xf32>, tensor<6x1xi64>, tensor<6x0xf32>) -> tensor<8x3xf32>
  return %s : tensor<8x3xf32>
}
// CHECK-LABEL: func.func @negative_empty_updates(
// CHECK: stablehlo.scatter

// Empty index vectors (0 components): indices have no elements.
func.func @negative_empty_indices(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<> : tensor<6x0xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<6x0xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_empty_indices(
// CHECK: stablehlo.scatter

// A result of another element type than the input.
func.func @negative_promoted_result(%x: tensor<8xf32>, %u: tensor<6xf32>) -> tensor<8xf64> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf64>
  return %s : tensor<8xf64>
}
// CHECK-LABEL: func.func @negative_promoted_result(
// CHECK: stablehlo.scatter

// Updates of another element type than the input and result.
func.func @negative_promoted_update(%x: tensor<8xf64>, %u: tensor<6xf32>) -> tensor<8xf64> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<8xf64>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf64>
  return %s : tensor<8xf64>
}
// CHECK-LABEL: func.func @negative_promoted_update(
// CHECK: stablehlo.scatter

// One run more than the rewrite splits into.
func.func @negative_five_runs(%x: tensor<10xf32>, %u: tensor<10xf32>) -> tensor<10xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [4], [5], [2], [3], [8], [9], [6], [7]]> : tensor<10x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<10xf32>, tensor<10x1xi64>, tensor<10xf32>) -> tensor<10xf32>
  return %s : tensor<10xf32>
}
// CHECK-LABEL: func.func @negative_five_runs(
// CHECK: stablehlo.scatter

// Three elements that do not follow one another: a run each.
func.func @negative_short_runs(%x: tensor<8xf32>, %u: tensor<3xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[6], [2], [5]]> : tensor<3x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<3x1xi64>, tensor<3xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_short_runs(
// CHECK: stablehlo.scatter

// Diagonal indices: two components ramp along the same update dimension,
// which is no box.
func.func @negative_diagonal(%x: tensor<4x4xf32>, %u: tensor<4xf32>) -> tensor<4x4xf32> {
  %idx = stablehlo.constant dense<[[0, 0], [1, 1], [2, 2], [3, 3]]> : tensor<4x2xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<4x4xf32>, tensor<4x2xi64>, tensor<4xf32>) -> tensor<4x4xf32>
  return %s : tensor<4x4xf32>
}
// CHECK-LABEL: func.func @negative_diagonal(
// CHECK: stablehlo.scatter

// Rows 0, 2, 4 and columns 6, 7, 0, 1: each run of columns writes every other
// row, which is no box.
func.func @negative_strided_rows(%x: tensor<8x8xf32>, %u: tensor<3x4xf32>) -> tensor<8x8xf32> {
  %idx = stablehlo.constant dense<[[[0, 6], [0, 7], [0, 0], [0, 1]],
                                   [[2, 6], [2, 7], [2, 0], [2, 1]],
                                   [[4, 6], [4, 7], [4, 0], [4, 1]]]> : tensor<3x4x2xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x8xf32>, tensor<3x4x2xi64>, tensor<3x4xf32>) -> tensor<8x8xf32>
  return %s : tensor<8x8xf32>
}
// CHECK-LABEL: func.func @negative_strided_rows(
// CHECK: stablehlo.scatter

// The same two runs along both rows of the updates: each run writes its
// elements twice.
func.func @negative_repeated_indices(%x: tensor<8xf32>, %u: tensor<2x4xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[[6], [7], [0], [1]], [[6], [7], [0], [1]]]> : tensor<2x4x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<2x4x1xi64>, tensor<2x4xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_repeated_indices(
// CHECK: stablehlo.scatter

// Rows 0, 1, 2, 2 and columns 6, 7, 0, 1: the runs along one dimension are
// not boxes along the other.
func.func @negative_runs_along_two_dims(%x: tensor<8x8xf32>, %u: tensor<4x4xf32>) -> tensor<8x8xf32> {
  %idx = stablehlo.constant dense<[[[0, 6], [0, 7], [0, 0], [0, 1]],
                                   [[1, 6], [1, 7], [1, 0], [1, 1]],
                                   [[2, 6], [2, 7], [2, 0], [2, 1]],
                                   [[2, 6], [2, 7], [2, 0], [2, 1]]]> : tensor<4x4x2xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8x8xf32>, tensor<4x4x2xi64>, tensor<4x4xf32>) -> tensor<8x8xf32>
  return %s : tensor<8x8xf32>
}
// CHECK-LABEL: func.func @negative_runs_along_two_dims(
// CHECK: stablehlo.scatter

// A window of two elements along an indexed dimension: adjacent positions
// write overlapping windows.
func.func @negative_indexed_update_window(%x: tensor<8xf32>, %u: tensor<4x2xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[4], [5], [0], [1]]> : tensor<4x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<4x1xi64>, tensor<4x2xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_indexed_update_window(
// CHECK: stablehlo.scatter

// A batching dimension.
func.func @negative_batching_dim(%x: tensor<2x8xf32>, %u: tensor<2x4xf32>) -> tensor<2x8xf32> {
  %idx = stablehlo.constant dense<[[[6], [7], [0], [1]], [[6], [7], [0], [1]]]> : tensor<2x4x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [1], input_batching_dims = [0], scatter_indices_batching_dims = [0], scatter_dims_to_operand_dims = [1], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<2x8xf32>, tensor<2x4x1xi64>, tensor<2x4xf32>) -> tensor<2x8xf32>
  return %s : tensor<2x8xf32>
}
// CHECK-LABEL: func.func @negative_batching_dim(
// CHECK: stablehlo.scatter

// Two inputs.
func.func @negative_two_inputs(%x: tensor<8xf32>, %y: tensor<8xf32>, %u: tensor<6xf32>, %v: tensor<6xf32>) -> (tensor<8xf32>, tensor<8xf32>) {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s, %t = "stablehlo.scatter"(%x, %y, %idx, %u, %v) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>, %c: tensor<f32>, %d: tensor<f32>):
    stablehlo.return %c, %d : tensor<f32>, tensor<f32>
  }) : (tensor<8xf32>, tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>, tensor<6xf32>) -> (tensor<8xf32>, tensor<8xf32>)
  return %s, %t : tensor<8xf32>, tensor<8xf32>
}
// CHECK-LABEL: func.func @negative_two_inputs(
// CHECK: stablehlo.scatter

// Each input holds 0, 1, 2, ... in row-major order.
func.func @main() {
  %f24 = stablehlo.iota dim = 0 : tensor<24xf32>
  %x0 = stablehlo.reshape %f24 : (tensor<24xf32>) -> tensor<4x3x2xf32>
  %f30 = stablehlo.iota dim = 0 : tensor<30xf32>
  %c100 = stablehlo.constant dense<100.0> : tensor<30xf32>
  %g30 = stablehlo.add %f30, %c100 : tensor<30xf32>
  %u0 = stablehlo.reshape %g30 : (tensor<30xf32>) -> tensor<3x2x5xf32>
  %r0 = func.call @clamped_level(%x0, %u0) : (tensor<4x3x2xf32>, tensor<3x2x5xf32>) -> tensor<4x3x2xf32>
  %e0 = stablehlo.constant dense<[[[100.0, 105.0], [110.0, 115.0], [120.0, 125.0]],
                                  [[101.0, 106.0], [111.0, 116.0], [121.0, 126.0]],
                                  [[102.0, 107.0], [112.0, 117.0], [122.0, 127.0]],
                                  [[104.0, 109.0], [114.0, 119.0], [124.0, 129.0]]]> : tensor<4x3x2xf32>
  "check.expect_eq"(%r0, %e0) : (tensor<4x3x2xf32>, tensor<4x3x2xf32>) -> ()

  %u0b = stablehlo.reshape %g30 : (tensor<30xf32>) -> tensor<5x3x2xf32>
  %r0b = func.call @clamped_leading_dim(%x0, %u0b) : (tensor<4x3x2xf32>, tensor<5x3x2xf32>) -> tensor<4x3x2xf32>
  %e0b = stablehlo.constant dense<[[[100.0, 101.0], [102.0, 103.0], [104.0, 105.0]],
                                   [[106.0, 107.0], [108.0, 109.0], [110.0, 111.0]],
                                   [[112.0, 113.0], [114.0, 115.0], [116.0, 117.0]],
                                   [[124.0, 125.0], [126.0, 127.0], [128.0, 129.0]]]> : tensor<4x3x2xf32>
  "check.expect_eq"(%r0b, %e0b) : (tensor<4x3x2xf32>, tensor<4x3x2xf32>) -> ()

  %x1 = stablehlo.iota dim = 0 : tensor<8xf32>
  %u1 = stablehlo.constant dense<[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]> : tensor<6xf32>
  %r1 = func.call @wrapped(%x1, %u1) : (tensor<8xf32>, tensor<6xf32>) -> tensor<8xf32>
  %e1 = stablehlo.constant dense<[13.0, 14.0, 15.0, 3.0, 4.0, 10.0, 11.0, 12.0]> : tensor<8xf32>
  "check.expect_eq"(%r1, %e1) : (tensor<8xf32>, tensor<8xf32>) -> ()

  %r2 = func.call @reversed_runs(%x1, %u1) : (tensor<8xf32>, tensor<6xf32>) -> tensor<8xf32>
  %e2 = stablehlo.constant dense<[12.0, 11.0, 10.0, 3.0, 4.0, 15.0, 14.0, 13.0]> : tensor<8xf32>
  "check.expect_eq"(%r2, %e2) : (tensor<8xf32>, tensor<8xf32>) -> ()

  %x2b = stablehlo.constant dense<0.0> : tensor<4x5xf32>
  %u2b = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]> : tensor<2x3xf32>
  %r2b = func.call @reversed_two_dims_sorted(%x2b, %u2b) : (tensor<4x5xf32>, tensor<2x3xf32>) -> tensor<4x5xf32>
  %e2b = stablehlo.constant dense<[[0.0, 0.0, 0.0, 0.0, 0.0],
                                   [0.0, 0.0, 6.0, 5.0, 4.0],
                                   [0.0, 0.0, 3.0, 2.0, 1.0],
                                   [0.0, 0.0, 0.0, 0.0, 0.0]]> : tensor<4x5xf32>
  "check.expect_eq"(%r2b, %e2b) : (tensor<4x5xf32>, tensor<4x5xf32>) -> ()

  %x3 = stablehlo.constant dense<0.0> : tensor<4x5x6xf32>
  %u3 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]> : tensor<3x2xf32>
  %r3 = func.call @one_box(%x3, %u3) : (tensor<4x5x6xf32>, tensor<3x2xf32>) -> tensor<4x5x6xf32>
  %b3 = stablehlo.slice %r3 [2:3, 1:3, 3:6] : (tensor<4x5x6xf32>) -> tensor<1x2x3xf32>
  %e3 = stablehlo.constant dense<[[[5.0, 3.0, 1.0], [6.0, 4.0, 2.0]]]> : tensor<1x2x3xf32>
  "check.expect_eq"(%b3, %e3) : (tensor<1x2x3xf32>, tensor<1x2x3xf32>) -> ()

  %x3b = stablehlo.constant dense<0.0> : tensor<4x2x3xf32>
  %u3b = stablehlo.constant dense<[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]> : tensor<1x3x2xf32>
  %r3b = func.call @same_rank_transpose_unit_dim(%x3b, %u3b) : (tensor<4x2x3xf32>, tensor<1x3x2xf32>) -> tensor<4x2x3xf32>
  %b3b = stablehlo.slice %r3b [2:3, 0:2, 0:3] : (tensor<4x2x3xf32>) -> tensor<1x2x3xf32>
  %e3b = stablehlo.constant dense<[[[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]]> : tensor<1x2x3xf32>
  "check.expect_eq"(%b3b, %e3b) : (tensor<1x2x3xf32>, tensor<1x2x3xf32>) -> ()

  %x4 = stablehlo.reshape %f24 : (tensor<24xf32>) -> tensor<3x8xf32>
  %u4 = stablehlo.constant dense<[50.0, 51.0, 52.0, 53.0, 54.0]> : tensor<5xf32>
  %r4 = func.call @first_row(%x4, %u4) : (tensor<3x8xf32>, tensor<5xf32>) -> tensor<3x8xf32>
  %e4 = stablehlo.constant dense<[[53.0, 54.0, 2.0, 3.0, 4.0, 50.0, 51.0, 52.0],
                                  [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                                  [16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0]]> : tensor<3x8xf32>
  "check.expect_eq"(%r4, %e4) : (tensor<3x8xf32>, tensor<3x8xf32>) -> ()

  %f32 = stablehlo.iota dim = 0 : tensor<32xf32>
  %x5 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<4x8xf32>
  %u5 = stablehlo.constant dense<[50.0, 51.0, 52.0, 53.0, 54.0, 55.0]> : tensor<6xf32>
  %r5 = func.call @leading_index_vector(%x5, %u5) : (tensor<4x8xf32>, tensor<6xf32>) -> tensor<4x8xf32>
  %e5 = stablehlo.constant dense<[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                                  [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
                                  [16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0],
                                  [53.0, 54.0, 55.0, 27.0, 28.0, 50.0, 51.0, 52.0]]> : tensor<4x8xf32>
  "check.expect_eq"(%r5, %e5) : (tensor<4x8xf32>, tensor<4x8xf32>) -> ()

  %u6 = stablehlo.constant dense<[[10.0, 11.0], [12.0, 13.0], [14.0, 15.0]]> : tensor<3x2xf32>
  %r6 = func.call @implicit_index_vector(%x1, %u6) : (tensor<8xf32>, tensor<3x2xf32>) -> tensor<8xf32>
  %e6 = stablehlo.constant dense<[11.0, 13.0, 15.0, 3.0, 4.0, 14.0, 12.0, 10.0]> : tensor<8xf32>
  "check.expect_eq"(%r6, %e6) : (tensor<8xf32>, tensor<8xf32>) -> ()

  // Updates that agree where two of them set one element.
  %u7 = stablehlo.constant dense<[[10.0, 11.0], [11.0, 12.0], [12.0, 13.0]]> : tensor<3x2xf32>
  %r7 = func.call @fewest_boxes(%x1, %u7) : (tensor<8xf32>, tensor<3x2xf32>) -> tensor<8xf32>
  %e7 = stablehlo.constant dense<[10.0, 11.0, 12.0, 13.0, 4.0, 5.0, 6.0, 7.0]> : tensor<8xf32>
  "check.expect_eq"(%r7, %e7) : (tensor<8xf32>, tensor<8xf32>) -> ()

  %u8 = stablehlo.constant dense<[10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0]> : tensor<8xf32>
  %r8 = func.call @four_runs(%x1, %u8) : (tensor<8xf32>, tensor<8xf32>) -> tensor<8xf32>
  %e8 = stablehlo.constant dense<[12.0, 13.0, 16.0, 17.0, 14.0, 15.0, 10.0, 11.0]> : tensor<8xf32>
  "check.expect_eq"(%r8, %e8) : (tensor<8xf32>, tensor<8xf32>) -> ()

  %x9 = stablehlo.reshape %f32 : (tensor<32xf32>) -> tensor<8x4xf32>
  %u9 = stablehlo.constant dense<[[100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                                  [200.0, 201.0, 202.0, 203.0, 204.0, 205.0]]> : tensor<2x6xf32>
  %r9 = func.call @unindexed_update_window(%x9, %u9) : (tensor<8x4xf32>, tensor<2x6xf32>) -> tensor<8x4xf32>
  %e9 = stablehlo.constant dense<[[103.0, 203.0, 2.0, 3.0],
                                  [104.0, 204.0, 6.0, 7.0],
                                  [105.0, 205.0, 10.0, 11.0],
                                  [12.0, 13.0, 14.0, 15.0],
                                  [16.0, 17.0, 18.0, 19.0],
                                  [100.0, 200.0, 22.0, 23.0],
                                  [101.0, 201.0, 26.0, 27.0],
                                  [102.0, 202.0, 30.0, 31.0]]> : tensor<8x4xf32>
  "check.expect_eq"(%r9, %e9) : (tensor<8x4xf32>, tensor<8x4xf32>) -> ()
  return
}
