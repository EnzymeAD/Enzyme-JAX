// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_op_canon" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// Dynamic single-window gather selecting one 2D slice out of a 3D operand
// lowers to dynamic_slice + reshape.
func.func @gather_single_window_3d(%src: tensor<4x22x54xf64>, %k: tensor<i64>) -> tensor<22x54xf64> {
  %idx = stablehlo.reshape %k : (tensor<i64>) -> tensor<1xi64>
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0, 1],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 0>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 22, 54>
  }> : (tensor<4x22x54xf64>, tensor<1xi64>) -> tensor<22x54xf64>
  return %0 : tensor<22x54xf64>
}

// CHECK-LABEL: func.func @gather_single_window_3d
// CHECK-SAME: (%[[SRC:.*]]: tensor<4x22x54xf64>, %[[K:.*]]: tensor<i64>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[DS:.*]] = stablehlo.dynamic_slice %[[SRC]], %[[K]], %[[C0]], %[[C0]], sizes = [1, 22, 54] : (tensor<4x22x54xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x22x54xf64>
// CHECK: %[[RES:.*]] = stablehlo.reshape %[[DS]] : (tensor<1x22x54xf64>) -> tensor<22x54xf64>
// CHECK: return %[[RES]]

// -----

// Multi-component single-window gather with a unit batch dimension extracts
// each coordinate and restores the unit batch dimension via reshape.
func.func @gather_single_window_multi_idx(%src: tensor<5x8x6xf64>, %idx: tensor<1x2xi32>) -> tensor<1x8xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0, 2],
      start_index_map = [0, 2],
      index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 8, 1>
  }> : (tensor<5x8x6xf64>, tensor<1x2xi32>) -> tensor<1x8xf64>
  return %0 : tensor<1x8xf64>
}

// CHECK-LABEL: func.func @gather_single_window_multi_idx
// CHECK-SAME: (%[[SRC:.*]]: tensor<5x8x6xf64>, %[[IDX:.*]]: tensor<1x2xi32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[FLAT:.*]] = stablehlo.reshape %[[IDX]] : (tensor<1x2xi32>) -> tensor<2xi32>
// CHECK: %[[S0:.*]] = stablehlo.slice %[[FLAT]] [0:1] : (tensor<2xi32>) -> tensor<1xi32>
// CHECK: %[[I0:.*]] = stablehlo.reshape %[[S0]] : (tensor<1xi32>) -> tensor<i32>
// CHECK: %[[S1:.*]] = stablehlo.slice %[[FLAT]] [1:2] : (tensor<2xi32>) -> tensor<1xi32>
// CHECK: %[[I1:.*]] = stablehlo.reshape %[[S1]] : (tensor<1xi32>) -> tensor<i32>
// CHECK: %[[DS:.*]] = stablehlo.dynamic_slice %[[SRC]], %[[I0]], %[[C0]], %[[I1]], sizes = [1, 8, 1] : (tensor<5x8x6xf64>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<1x8x1xf64>
// CHECK: %[[RES:.*]] = stablehlo.reshape %[[DS]] : (tensor<1x8x1xf64>) -> tensor<1x8xf64>
// CHECK: return %[[RES]]

// -----

// Unsigned start_indices keep their unsigned element type on the zero starts.
func.func @gather_single_window_unsigned(%src: tensor<4x8xf64>, %k: tensor<1xui32>) -> tensor<8xf64> {
  %0 = "stablehlo.gather"(%src, %k) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 0>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 8>
  }> : (tensor<4x8xf64>, tensor<1xui32>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// CHECK-LABEL: func.func @gather_single_window_unsigned
// CHECK-NOT: stablehlo.gather
// CHECK: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
// CHECK: %[[K0:.*]] = stablehlo.reshape %arg1 : (tensor<1xui32>) -> tensor<ui32>
// CHECK: %[[DS:.*]] = stablehlo.dynamic_slice %arg0, %[[K0]], %[[C0]], sizes = [1, 8] : (tensor<4x8xf64>, tensor<ui32>, tensor<ui32>) -> tensor<1x8xf64>
// CHECK: stablehlo.reshape %[[DS]] : (tensor<1x8xf64>) -> tensor<8xf64>

// -----

// Sharding on the gather is preserved on the replacement op.
sdy.mesh @mesh = <["x"=2]>
func.func @gather_single_window_sharding(%src: tensor<4x8xf64>, %k: tensor<1xi64>) -> tensor<8xf64> {
  %0 = "stablehlo.gather"(%src, %k) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 0>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 8>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x8xf64>, tensor<1xi64>) -> tensor<8xf64>
  return %0 : tensor<8xf64>
}

// CHECK-LABEL: func.func @gather_single_window_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.dynamic_slice
// CHECK: stablehlo.reshape
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>

// -----

// Multi-window gather (batch dim > 1) must stay a gather.
func.func @gather_multi_window_bails(%src: tensor<4x8xf64>, %idx: tensor<3x1xi64>) -> tensor<3x8xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 8>
  }> : (tensor<4x8xf64>, tensor<3x1xi64>) -> tensor<3x8xf64>
  return %0 : tensor<3x8xf64>
}

// CHECK-LABEL: func.func @gather_multi_window_bails
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: "stablehlo.gather"

// -----

// Zero-batch-dim gather (0 windows) must NOT be treated as a single window.
func.func @gather_zero_batch_bails(%src: tensor<4x8xf64>, %idx: tensor<0x1xi64>) -> tensor<0x8xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 8>
  }> : (tensor<4x8xf64>, tensor<0x1xi64>) -> tensor<0x8xf64>
  return %0 : tensor<0x8xf64>
}

// CHECK-LABEL: func.func @gather_zero_batch_bails
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: "stablehlo.gather"

// -----

// Gather with operand_batching_dims must bail.
func.func @gather_batching_dim_bails(%src: tensor<1x4x8xf64>, %idx: tensor<1x1xi64>) -> tensor<1x8xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [1],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1],
      index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1, 8>
  }> : (tensor<1x4x8xf64>, tensor<1x1xi64>) -> tensor<1x8xf64>
  return %0 : tensor<1x8xf64>
}

// CHECK-LABEL: func.func @gather_batching_dim_bails
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: "stablehlo.gather"

// -----

// Collapsed slice dim with slice_size 0 must bail (dynamic_slice produces
// 0 elements while gather collapses the dim).
func.func @gather_zero_collapsed_slice_bails(%src: tensor<0x4xf64>, %idx: tensor<1xi64>) -> tensor<4xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 0>,
    indices_are_sorted = false,
    slice_sizes = array<i64: 0, 4>
  }> : (tensor<0x4xf64>, tensor<1xi64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

// CHECK-LABEL: func.func @gather_zero_collapsed_slice_bails
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: "stablehlo.gather"

// -----

// Rank-0 operand must bail (StableHLO dynamic_slice with 0 start_indices
// fails assembly round-trip).
func.func @gather_rank0_operand_bails(%src: tensor<f64>, %idx: tensor<1x0xi64>) -> tensor<1xf64> {
  %0 = "stablehlo.gather"(%src, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [],
      collapsed_slice_dims = [],
      start_index_map = [],
      index_vector_dim = 1>,
    indices_are_sorted = false,
    slice_sizes = array<i64>
  }> : (tensor<f64>, tensor<1x0xi64>) -> tensor<1xf64>
  return %0 : tensor<1xf64>
}

// CHECK-LABEL: func.func @gather_rank0_operand_bails
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: "stablehlo.gather"
