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

// A scatter into an empty operand stays in place (previously divided by zero
// when aligning a cut against the trailing dimension size 0).
func.func @zero_operand_scatter(%x: tensor<0xf64>, %u: tensor<2x2xf64>) -> tensor<0xf64> {
  %idx = stablehlo.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 2>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<0xf64>, tensor<2x2xi64>, tensor<2x2xf64>) -> tensor<0xf64>
  return %s : tensor<0xf64>
}

// CHECK-LABEL: func.func @zero_operand_scatter(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<0xf64>, %[[V1:[^ ,:)]+]]: tensor<2x2xf64>) -> tensor<0xf64> {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<{{\[\[}}1, 2], [3, 4]]> : tensor<2x2xi64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = "stablehlo.scatter"(%[[V0]], %[[V2]], %[[V1]]) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 2>}> ({
// CHECK-NEXT: ^bb0(%[[V4:[^ ,:)]+]]: tensor<f64>, %[[V5:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: stablehlo.return %[[V5]] : tensor<f64>
// CHECK-NEXT: }) : (tensor<0xf64>, tensor<2x2xi64>, tensor<2x2xf64>) -> tensor<0xf64>
// CHECK-NEXT: return %[[V3]] : tensor<0xf64>
// CHECK-NEXT: }

// Empty iota-based indices with a stride that does not divide the operand
// stay in place (previously produced a negative reach that wrapped in alignTo).
func.func @empty_iota_strided_scatter(%x: tensor<5xf64>, %u: tensor<0xf64>) -> tensor<5xf64> {
  %i = stablehlo.iota dim = 0 : tensor<0x1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<0x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<0x1xi64>
  %m = stablehlo.multiply %i, %c3 : tensor<0x1xi64>
  %idx = stablehlo.add %m, %c1 : tensor<0x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<5xf64>, tensor<0x1xi64>, tensor<0xf64>) -> tensor<5xf64>
  return %s : tensor<5xf64>
}

// CHECK-LABEL: func.func @empty_iota_strided_scatter(
// CHECK-SAME: %[[V0:[^ ,:)]+]]: tensor<5xf64>, %[[V1:[^ ,:)]+]]: tensor<0xf64>) -> tensor<5xf64> {
// CHECK-NEXT: %[[V2:[^ ,:)]+]] = stablehlo.constant dense<1> : tensor<0x1xi64>
// CHECK-NEXT: %[[V3:[^ ,:)]+]] = stablehlo.constant dense<3> : tensor<0x1xi64>
// CHECK-NEXT: %[[V4:[^ ,:)]+]] = stablehlo.iota dim = 0 : tensor<0x1xi64>
// CHECK-NEXT: %[[V5:[^ ,:)]+]] = stablehlo.multiply %[[V4]], %[[V3]] : tensor<0x1xi64>
// CHECK-NEXT: %[[V6:[^ ,:)]+]] = stablehlo.add %[[V5]], %[[V2]] : tensor<0x1xi64>
// CHECK-NEXT: %[[V7:[^ ,:)]+]] = "stablehlo.scatter"(%[[V0]], %[[V6]], %[[V1]]) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
// CHECK-NEXT: ^bb0(%[[V8:[^ ,:)]+]]: tensor<f64>, %[[V9:[^ ,:)]+]]: tensor<f64>):
// CHECK-NEXT: stablehlo.return %[[V9]] : tensor<f64>
// CHECK-NEXT: }) : (tensor<5xf64>, tensor<0x1xi64>, tensor<0xf64>) -> tensor<5xf64>
// CHECK-NEXT: return %[[V7]] : tensor<5xf64>
// CHECK-NEXT: }
