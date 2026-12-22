// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_op_canon;scatter_op_canon" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The grid analysis reads the offset of a constant index from its first
// element, which a constant without elements does not have.

// No points to read.
func.func @empty_grid(%x: tensor<1x2x2xf32>) -> tensor<0xf32> {
  %idx = stablehlo.constant dense<> : tensor<0x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1, 2], start_index_map = [0, 2], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 1>}> : (tensor<1x2x2xf32>, tensor<0x2xi64>) -> tensor<0xf32>
  return %g : tensor<0xf32>
}

// CHECK-LABEL: func.func @empty_grid
// CHECK: stablehlo.gather

// No index components: each point reads the whole operand.
func.func @no_components(%x: tensor<2xf32>) -> tensor<2xf32> {
  %idx = stablehlo.constant dense<> : tensor<2x0xi32>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<2xf32>, tensor<2x0xi32>) -> tensor<2xf32>
  return %g : tensor<2xf32>
}

// CHECK-LABEL: func.func @no_components
// CHECK: stablehlo.gather

// Indices without elements that are evaluated.
func.func @empty_computed(%x: tensor<8xf32>) -> tensor<0xf32> {
  %i = stablehlo.iota dim = 0 : tensor<0x1xi64>
  %c = stablehlo.constant dense<3> : tensor<0x1xi64>
  %idx = stablehlo.remainder %i, %c : tensor<0x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<0x1xi64>) -> tensor<0xf32>
  return %g : tensor<0xf32>
}

// CHECK-LABEL: func.func @empty_computed
// CHECK: stablehlo.gather

// A piece of a concatenation without elements; the other piece is a run.
func.func @empty_piece(%x: tensor<8xf32>) -> tensor<3xf32> {
  %e = stablehlo.constant dense<> : tensor<0x1xi64>
  %c = stablehlo.constant dense<[[2], [3], [4]]> : tensor<3x1xi64>
  %idx = stablehlo.concatenate %e, %c, dim = 0 : (tensor<0x1xi64>, tensor<3x1xi64>) -> tensor<3x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<8xf32>, tensor<3x1xi64>) -> tensor<3xf32>
  return %g : tensor<3xf32>
}

// CHECK-LABEL: func.func @empty_piece
// CHECK-SAME: (%[[X:.+]]: tensor<8xf32>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [2:5] : (tensor<8xf32>) -> tensor<3xf32>
// CHECK-NEXT: return %[[S]] : tensor<3xf32>

// A scatter at no index.
func.func @empty_scatter(%x: tensor<8xf32>, %u: tensor<0xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<> : tensor<0x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<8xf32>, tensor<0x1xi64>, tensor<0xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}

// CHECK-LABEL: func.func @empty_scatter
// CHECK: stablehlo.scatter
