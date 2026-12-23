// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_op_canon" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// 1. JAX-style 3D lower clamp with offset_dims: x[maximum(arange(5) - 1, 0), :, :]
func.func @gather_lower_clamp_offset_dims(%x: tensor<5x4x4xf32>) -> tensor<5x4x4xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5x1xi64>
  %sub = stablehlo.subtract %iota, %c1 : tensor<5x1xi64>
  %idx = stablehlo.maximum %sub, %c0 : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1, 2],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 4, 4>
  }> : (tensor<5x4x4xf32>, tensor<5x1xi64>) -> tensor<5x4x4xf32>
  return %g : tensor<5x4x4xf32>
}

// CHECK-LABEL: func.func @gather_lower_clamp_offset_dims
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5x4x4xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [0:4, 0:4, 0:4] : (tensor<5x4x4xf32>) -> tensor<4x4x4xf32>
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[BOX]] [0:1, 0:4, 0:4] : (tensor<4x4x4xf32>) -> tensor<1x4x4xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[EDGE]], %[[BOX]], dim = 0 : (tensor<1x4x4xf32>, tensor<4x4x4xf32>) -> tensor<5x4x4xf32>
// CHECK: return %[[CAT]] : tensor<5x4x4xf32>

// -----

// 2. Upper clamp with implicit index_vector_dim = 1 on minor axis (axis 1).
func.func @gather_upper_clamp_minor_axis(%x: tensor<4x5xf32>) -> tensor<4x5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5xi64>
  %c4 = stablehlo.constant dense<4> : tensor<5xi64>
  %add = stablehlo.add %iota, %c1 : tensor<5xi64>
  %idx = stablehlo.minimum %add, %c4 : tensor<5xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [0],
      collapsed_slice_dims = [1],
      start_index_map = [1],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 4, 1>
  }> : (tensor<4x5xf32>, tensor<5xi64>) -> tensor<4x5xf32>
  return %g : tensor<4x5xf32>
}

// CHECK-LABEL: func.func @gather_upper_clamp_minor_axis
// CHECK-SAME: (%[[INPUT:.+]]: tensor<4x5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [0:4, 1:5] : (tensor<4x5xf32>) -> tensor<4x4xf32>
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[BOX]] [0:4, 3:4] : (tensor<4x4xf32>) -> tensor<4x1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[BOX]], %[[EDGE]], dim = 1 : (tensor<4x4xf32>, tensor<4x1xf32>) -> tensor<4x5xf32>
// CHECK: return %[[CAT]] : tensor<4x5xf32>

// -----

// 3. Double clamp via stablehlo.clamp with non-unit stride: clamp(1, 2*iota - 2, 4).
func.func @gather_double_clamp_strided(%x: tensor<6xf32>) -> tensor<6xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<6x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<6x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<6x1xi64>
  %mul = stablehlo.multiply %iota, %c2 : tensor<6x1xi64>
  %sub = stablehlo.subtract %mul, %c2 : tensor<6x1xi64>
  %idx = stablehlo.clamp %c1, %sub, %c4 : tensor<6x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %g : tensor<6xf32>
}

// CHECK-LABEL: func.func @gather_double_clamp_strided
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [1:5]
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: return %[[CAT]]

// -----

// 4. Select + compare boundary clamp: select(iota == 0, 0, iota - 1).
func.func @gather_select_boundary(%x: tensor<5xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %eq = stablehlo.compare EQ, %iota, %c0 : (tensor<5x1xi64>, tensor<5x1xi64>) -> tensor<5x1xi1>
  %sub = stablehlo.subtract %iota, %c1 : tensor<5x1xi64>
  %idx = stablehlo.select %eq, %c0, %sub : tensor<5x1xi1>, tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_select_boundary
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [0:4]
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: return %[[CAT]]

// -----

// 5. Multi-axis simultaneous clamp + batching dim + transposed grid dims.
func.func @gather_batched_multiaxis_transposed(%x: tensor<3x4x5xf32>) -> tensor<3x5x4xf32> {
  %i = stablehlo.iota dim = 2 : tensor<3x5x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<3x5x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<3x5x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<3x5x4x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<3x5x4x1xi64>
  %im1 = stablehlo.subtract %i, %c1 : tensor<3x5x4x1xi64>
  %ci = stablehlo.maximum %im1, %c0 : tensor<3x5x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<3x5x4x1xi64>
  %cj = stablehlo.minimum %jp1, %c4 : tensor<3x5x4x1xi64>
  %idx = stablehlo.concatenate %ci, %cj, dim = 3 : (tensor<3x5x4x1xi64>, tensor<3x5x4x1xi64>) -> tensor<3x5x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [1, 2],
      operand_batching_dims = [0],
      start_indices_batching_dims = [0],
      start_index_map = [1, 2],
      index_vector_dim = 3
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<3x4x5xf32>, tensor<3x5x4x2xi64>) -> tensor<3x5x4xf32>
  return %g : tensor<3x5x4xf32>
}

// CHECK-LABEL: func.func @gather_batched_multiaxis_transposed
// CHECK-SAME: (%[[INPUT:.+]]: tensor<3x4x5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %[[INPUT]]
// CHECK: stablehlo.concatenate {{.*}}, dim = 1
// CHECK: %[[CAT:.+]] = stablehlo.concatenate {{.*}}, dim = 2
// CHECK: %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[CAT]], dims = [0, 2, 1] : (tensor<3x4x5xf32>) -> tensor<3x5x4xf32>
// CHECK: return %[[BCAST]]

// -----

// 6. Degenerate fully-constant clamp: maximum(iota + 10, 3) -> min(..., 3) -> constant 3.
func.func @gather_degenerate_constant_clamp(%x: tensor<6xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<5x1xi64>
  %c10 = stablehlo.constant dense<10> : tensor<5x1xi64>
  %add = stablehlo.add %iota, %c10 : tensor<5x1xi64>
  %idx = stablehlo.minimum %add, %c3 : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<6xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_degenerate_constant_clamp
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[SLICE:.+]] = stablehlo.slice %[[INPUT]] [3:4] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK: %[[RESHAPE:.+]] = stablehlo.reshape %[[SLICE]] : (tensor<1xf32>) -> tensor<f32>
// CHECK: %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[RESHAPE]], dims = [] : (tensor<f32>) -> tensor<5xf32>
// CHECK: return %[[BCAST]]

// -----

// 7. Constant-folded clamped ramp: dense<[0, 0, 1, 2, 3]>.
func.func @gather_constant_clamped_ramp(%x: tensor<5xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[0, 0, 1, 2, 3]> : tensor<5xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_constant_clamped_ramp
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %[[INPUT]] [0:4]
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: return %[[CAT]]

// -----

// 8. Negative stride with clamp: maximum(4 - iota, 1) -> [4, 3, 2, 1, 1].
func.func @gather_negative_stride_clamp(%x: tensor<6xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %sub = stablehlo.subtract %c4, %iota : tensor<5x1xi64>
  %idx = stablehlo.maximum %sub, %c1 : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<6xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_negative_stride_clamp
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %[[INPUT]] [1:5]
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: %[[REV:.+]] = stablehlo.reverse %[[CAT]], dims = [0]
// CHECK: return %[[REV]]

// -----

// 9. Concatenated grid index: concat([0], iota(4), dim=0).
func.func @gather_concat_clamped_index(%x: tensor<5xf32>) -> tensor<5xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<1xi64>
  %iota = stablehlo.iota dim = 0 : tensor<4xi64>
  %idx = stablehlo.concatenate %c0, %iota, dim = 0 : (tensor<1xi64>, tensor<4xi64>) -> tensor<5xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_concat_clamped_index
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.slice %[[INPUT]] [0:4]
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: return %[[CAT]]

// -----

// Out-of-bounds clamp (lowerBound >= dimSize) must keep gather because slice
// cannot represent StableHLO gather's out-of-bounds clamping semantics here.
func.func @negative_gather_oob_clamp(%x: tensor<4xf32>) -> tensor<4xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4x1xi64>
  %idx = stablehlo.maximum %iota, %c5 : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

// CHECK-LABEL: func.func @negative_gather_oob_clamp(
// CHECK: stablehlo.gather

// -----

// Unsigned underflow (ui32 iota - 1 wraps at 0) must keep gather.
func.func @negative_gather_unsigned_underflow(%x: tensor<5xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xui32>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xui32>
  %c0 = stablehlo.constant dense<0> : tensor<5x1xui32>
  %sub = stablehlo.subtract %iota, %c1 : tensor<5x1xui32>
  %idx = stablehlo.maximum %sub, %c0 : tensor<5x1xui32>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5x1xui32>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @negative_gather_unsigned_underflow(
// CHECK: stablehlo.gather

// -----

// Diagonal gather reusing one grid dim across two operand axes must keep gather.
func.func @negative_gather_diagonal_clamped(%x: tensor<4x4xf32>) -> tensor<4xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xi64>
  %sub = stablehlo.subtract %iota, %c1 : tensor<4x1xi64>
  %clamped = stablehlo.maximum %sub, %c0 : tensor<4x1xi64>
  %idx = stablehlo.concatenate %clamped, %iota, dim = 1 : (tensor<4x1xi64>, tensor<4x1xi64>) -> tensor<4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      start_index_map = [0, 1],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x4xf32>, tensor<4x2xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

// CHECK-LABEL: func.func @negative_gather_diagonal_clamped(
// CHECK: stablehlo.gather

// -----

// A clamped end need not repeat: [0, 2, 5, 8] is maximum(3 * iota - 1, 0).
func.func @gather_single_element_clamped_endpoint(%x: tensor<9xf32>) -> tensor<4xf32> {
  %idx = stablehlo.constant dense<[[0], [2], [5], [8]]> : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<9xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

// CHECK-LABEL: func.func @gather_single_element_clamped_endpoint
// CHECK-SAME: (%[[INPUT:.+]]: tensor<9xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[INPUT]] [0:1] : (tensor<9xf32>) -> tensor<1xf32>
// CHECK: %[[MID:.+]] = stablehlo.slice %[[INPUT]] [2:9:3] : (tensor<9xf32>) -> tensor<3xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[EDGE]], %[[MID]], dim = 0 : (tensor<1xf32>, tensor<3xf32>) -> tensor<4xf32>
// CHECK: return %[[CAT]] : tensor<4xf32>

// -----

// Scalar clamp bounds apply to every entry along index_vector_dim: both axes
// read clamp(1, 2 * iota, 4) = [1, 2, 4, 4].
func.func @gather_scalar_clamp_all_components(%x: tensor<6x6xf32>) -> tensor<4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %base = stablehlo.concatenate %k, %j, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x4x2xi64>
  %scaled = stablehlo.multiply %base, %c2 : tensor<4x4x2xi64>
  %lo = stablehlo.constant dense<1> : tensor<i64>
  %hi = stablehlo.constant dense<4> : tensor<i64>
  %idx = stablehlo.clamp %lo, %scaled, %hi : (tensor<i64>, tensor<4x4x2xi64>, tensor<i64>) -> tensor<4x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      start_index_map = [0, 1],
      index_vector_dim = 2
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<6x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @gather_scalar_clamp_all_components
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6x6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [1:5, 1:5] : (tensor<6x6xf32>) -> tensor<4x4xf32>
// CHECK: %[[LO0:.+]] = stablehlo.slice %[[BOX]] [0:1, 0:4]
// CHECK: %[[MID0:.+]] = stablehlo.slice %[[BOX]] [1:4:2, 0:4]
// CHECK: %[[HI0:.+]] = stablehlo.slice %[[BOX]] [3:4, 0:4]
// CHECK: %[[CAT0:.+]] = stablehlo.concatenate %[[LO0]], %[[MID0]], %[[HI0]], dim = 0
// CHECK: %[[LO1:.+]] = stablehlo.slice %[[CAT0]] [0:4, 0:1]
// CHECK: %[[MID1:.+]] = stablehlo.slice %[[CAT0]] [0:4, 1:4:2]
// CHECK: %[[HI1:.+]] = stablehlo.slice %[[CAT0]] [0:4, 3:4]
// CHECK: %[[CAT1:.+]] = stablehlo.concatenate %[[LO1]], %[[MID1]], %[[HI1]], dim = 1
// CHECK: return %[[CAT1]] : tensor<4x4xf32>

// -----

// A slice down to one entry along index_vector_dim selects that entry: the
// second axis reads minimum(iota + 1, 3).
func.func @gather_slice_selects_component(%x: tensor<6x6xf32>) -> tensor<4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %base = stablehlo.concatenate %k, %j, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %s0 = stablehlo.slice %base [0:4, 0:4, 0:1] : (tensor<4x4x2xi64>) -> tensor<4x4x1xi64>
  %s1 = stablehlo.slice %base [0:4, 0:4, 1:2] : (tensor<4x4x2xi64>) -> tensor<4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x4x1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4x4x1xi64>
  %s1p = stablehlo.add %s1, %c1 : tensor<4x4x1xi64>
  %s1c = stablehlo.minimum %s1p, %c3 : tensor<4x4x1xi64>
  %idx = stablehlo.concatenate %s0, %s1c, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      start_index_map = [0, 1],
      index_vector_dim = 2
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<6x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @gather_slice_selects_component
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6x6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [0:4, 1:4] : (tensor<6x6xf32>) -> tensor<4x3xf32>
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[BOX]] [0:4, 2:3] : (tensor<4x3xf32>) -> tensor<4x1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[BOX]], %[[EDGE]], dim = 1 : (tensor<4x3xf32>, tensor<4x1xf32>) -> tensor<4x4xf32>
// CHECK: return %[[CAT]] : tensor<4x4xf32>

// -----

// An index operand with several users is traced once: without memoizing the
// analysis, this chain of `v + v` takes 2^40 steps. The 5000 elements keep the
// evaluating iota matcher (at most 4096) out of the way.
func.func @gather_shared_index_operands(%x: tensor<5000xf32>) -> tensor<5000xf32> {
  %v0 = stablehlo.iota dim = 0 : tensor<5000x1xi64>
  %v1 = stablehlo.add %v0, %v0 : tensor<5000x1xi64>
  %v2 = stablehlo.add %v1, %v1 : tensor<5000x1xi64>
  %v3 = stablehlo.add %v2, %v2 : tensor<5000x1xi64>
  %v4 = stablehlo.add %v3, %v3 : tensor<5000x1xi64>
  %v5 = stablehlo.add %v4, %v4 : tensor<5000x1xi64>
  %v6 = stablehlo.add %v5, %v5 : tensor<5000x1xi64>
  %v7 = stablehlo.add %v6, %v6 : tensor<5000x1xi64>
  %v8 = stablehlo.add %v7, %v7 : tensor<5000x1xi64>
  %v9 = stablehlo.add %v8, %v8 : tensor<5000x1xi64>
  %v10 = stablehlo.add %v9, %v9 : tensor<5000x1xi64>
  %v11 = stablehlo.add %v10, %v10 : tensor<5000x1xi64>
  %v12 = stablehlo.add %v11, %v11 : tensor<5000x1xi64>
  %v13 = stablehlo.add %v12, %v12 : tensor<5000x1xi64>
  %v14 = stablehlo.add %v13, %v13 : tensor<5000x1xi64>
  %v15 = stablehlo.add %v14, %v14 : tensor<5000x1xi64>
  %v16 = stablehlo.add %v15, %v15 : tensor<5000x1xi64>
  %v17 = stablehlo.add %v16, %v16 : tensor<5000x1xi64>
  %v18 = stablehlo.add %v17, %v17 : tensor<5000x1xi64>
  %v19 = stablehlo.add %v18, %v18 : tensor<5000x1xi64>
  %v20 = stablehlo.add %v19, %v19 : tensor<5000x1xi64>
  %v21 = stablehlo.add %v20, %v20 : tensor<5000x1xi64>
  %v22 = stablehlo.add %v21, %v21 : tensor<5000x1xi64>
  %v23 = stablehlo.add %v22, %v22 : tensor<5000x1xi64>
  %v24 = stablehlo.add %v23, %v23 : tensor<5000x1xi64>
  %v25 = stablehlo.add %v24, %v24 : tensor<5000x1xi64>
  %v26 = stablehlo.add %v25, %v25 : tensor<5000x1xi64>
  %v27 = stablehlo.add %v26, %v26 : tensor<5000x1xi64>
  %v28 = stablehlo.add %v27, %v27 : tensor<5000x1xi64>
  %v29 = stablehlo.add %v28, %v28 : tensor<5000x1xi64>
  %v30 = stablehlo.add %v29, %v29 : tensor<5000x1xi64>
  %v31 = stablehlo.add %v30, %v30 : tensor<5000x1xi64>
  %v32 = stablehlo.add %v31, %v31 : tensor<5000x1xi64>
  %v33 = stablehlo.add %v32, %v32 : tensor<5000x1xi64>
  %v34 = stablehlo.add %v33, %v33 : tensor<5000x1xi64>
  %v35 = stablehlo.add %v34, %v34 : tensor<5000x1xi64>
  %v36 = stablehlo.add %v35, %v35 : tensor<5000x1xi64>
  %v37 = stablehlo.add %v36, %v36 : tensor<5000x1xi64>
  %v38 = stablehlo.add %v37, %v37 : tensor<5000x1xi64>
  %v39 = stablehlo.add %v38, %v38 : tensor<5000x1xi64>
  %v40 = stablehlo.add %v39, %v39 : tensor<5000x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5000x1xi64>
  %cmax = stablehlo.constant dense<4999> : tensor<5000x1xi64>
  %lo = stablehlo.maximum %v40, %c0 : tensor<5000x1xi64>
  %idx = stablehlo.minimum %lo, %cmax : tensor<5000x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5000xf32>, tensor<5000x1xi64>) -> tensor<5000xf32>
  return %g : tensor<5000xf32>
}

// CHECK-LABEL: func.func @gather_shared_index_operands
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5000xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[INPUT]] [4999:5000] : (tensor<5000xf32>) -> tensor<1xf32>
// CHECK: %[[REPEAT:.+]] = stablehlo.broadcast_in_dim %[[EDGE]], dims = [0] : (tensor<1xf32>) -> tensor<4999xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %{{.+}}, %[[REPEAT]], dim = 0
// CHECK: return %[[CAT]] : tensor<5000xf32>

// -----

// Indices that involve no clamp take the same path: a constant index is a
// slice broadcast over the batch.
func.func @gather_constant_index(%x: tensor<5xf32>) -> tensor<4xf32> {
  %idx = stablehlo.constant dense<2> : tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

// CHECK-LABEL: func.func @gather_constant_index
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[ELEMENT:.+]] = stablehlo.slice %[[INPUT]] [2:3] : (tensor<5xf32>) -> tensor<1xf32>
// CHECK: %[[SCALAR:.+]] = stablehlo.reshape %[[ELEMENT]] : (tensor<1xf32>) -> tensor<f32>
// CHECK: %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SCALAR]], dims = [] : (tensor<f32>) -> tensor<4xf32>
// CHECK: return %[[BCAST]] : tensor<4xf32>

// -----

// Unsigned ui32 clamped indices without wraparound: min(iota + 1, 3).
func.func @gather_ui32_clamped(%x: tensor<4xf32>) -> tensor<4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x1xui32>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xui32>
  %c3 = stablehlo.constant dense<3> : tensor<4x1xui32>
  %kp1 = stablehlo.add %k, %c1 : tensor<4x1xui32>
  %clamped = stablehlo.minimum %kp1, %c3 : tensor<4x1xui32>
  %g = "stablehlo.gather"(%x, %clamped) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf32>, tensor<4x1xui32>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}

// CHECK-LABEL: func.func @gather_ui32_clamped
// CHECK-SAME: (%[[INPUT:.+]]: tensor<4xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[BOX:.+]] = stablehlo.slice %[[INPUT]] [1:4] : (tensor<4xf32>) -> tensor<3xf32>
// CHECK: %[[EDGE:.+]] = stablehlo.slice %[[BOX]] [2:3] : (tensor<3xf32>) -> tensor<1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[BOX]], %[[EDGE]], dim = 0 : (tensor<3xf32>, tensor<1xf32>) -> tensor<4xf32>
// CHECK: return %[[CAT]] : tensor<4xf32>

// -----

// Signed i8 wraparound (7 * 20 = 140 wraps to -116 -> max(-116, 0) = 0) must
// keep the gather.
func.func @negative_gather_i8_wrap(%x: tensor<8xf32>) -> tensor<8xf32> {
  %k = stablehlo.iota dim = 0 : tensor<8x1xi8>
  %c20 = stablehlo.constant dense<20> : tensor<8x1xi8>
  %c0 = stablehlo.constant dense<0> : tensor<8x1xi8>
  %c7 = stablehlo.constant dense<7> : tensor<8x1xi8>
  %k20 = stablehlo.multiply %k, %c20 : tensor<8x1xi8>
  %lo = stablehlo.maximum %k20, %c0 : tensor<8x1xi8>
  %idx = stablehlo.minimum %lo, %c7 : tensor<8x1xi8>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<8xf32>, tensor<8x1xi8>) -> tensor<8xf32>
  return %g : tensor<8xf32>
}

// CHECK-LABEL: func.func @negative_gather_i8_wrap(
// CHECK: stablehlo.gather

// -----

// Clamped gather canonicalization preserves sdy.sharding on the rewritten
// result, and when a no-op clamp folds to the operand itself it rewrites only
// if the operand already carries the gather's sharding. The folded cases use
// 5000 elements to bypass the evaluating iota matcher (capped at 4096) and
// exercise the clamped path directly.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @gather_clamped_preserves_sharding(
    %arg0: tensor<6x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> tensor<6x4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<6x4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<6x4x4x1xi64>
  %i = stablehlo.iota dim = 2 : tensor<6x4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6x4x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<6x4x4x1xi64>
  %km1 = stablehlo.subtract %k, %c1 : tensor<6x4x4x1xi64>
  %k_clamped = stablehlo.maximum %km1, %c0 : tensor<6x4x4x1xi64>
  %idx = stablehlo.concatenate %k_clamped, %j, %i, dim = 3 : (tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>) -> tensor<6x4x4x3xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      index_vector_dim = 3,
      start_index_map = [0, 1, 2]
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x4x4xf32>, tensor<6x4x4x3xi64>) -> tensor<6x4x4xf32>
  return %0 : tensor<6x4x4xf32>
}

// CHECK-LABEL: func.func @gather_clamped_preserves_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}

func.func @gather_folded_same_sharding(
    %arg0: tensor<5000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<5000xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5000x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5000x1xi64>
  %idx = stablehlo.maximum %k, %c0 : tensor<5000x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<5000xf32>, tensor<5000x1xi64>) -> tensor<5000xf32>
  return %0 : tensor<5000xf32>
}

// CHECK-LABEL: func.func @gather_folded_same_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: return %arg0

func.func @gather_folded_other_sharding(
    %arg0: tensor<5000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<5000xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5000x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5000x1xi64>
  %idx = stablehlo.maximum %k, %c0 : tensor<5000x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<5000xf32>, tensor<5000x1xi64>) -> tensor<5000xf32>
  return %0 : tensor<5000xf32>
}

// CHECK-LABEL: func.func @gather_folded_other_sharding
// CHECK: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>}

// Indices without a clamp, which the iota matcher reads too, take the clamped
// path first: one column of a matrix is sliced in the layout of the matrix,
// not out of its flattening, and the slice carries the gather's sharding.
func.func @gather_column_keeps_layout(
    %arg0: tensor<6x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}) -> tensor<4xf32> {
  %idx = stablehlo.constant dense<[[1, 3], [2, 3], [3, 3], [4, 3]]> : tensor<4x2xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 1,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<6x8xf32>, tensor<4x2xi64>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// CHECK-LABEL: func.func @gather_column_keeps_layout
// CHECK-SAME: (%[[INPUT:.+]]: tensor<6x8xf32>
// CHECK-NOT: stablehlo.gather
// CHECK: %[[SLICE:.+]] = stablehlo.slice %[[INPUT]] [1:5, 3:4] : (tensor<6x8xf32>) -> tensor<4x1xf32>
// CHECK: %[[COLUMN:.+]] = stablehlo.reshape %[[SLICE]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4x1xf32>) -> tensor<4xf32>
// CHECK: return %[[COLUMN]] : tensor<4xf32>

// -----

// A strided run up to the end of the operand is one slice. The limit the iota
// matcher gives it, 1 + 5 * 2, lies past the end, which that matcher reads as
// indices for the gather to clamp.
func.func @gather_strided_to_the_end(%x: tensor<10xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[[1], [3], [5], [7], [9]]> : tensor<5x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<10xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @gather_strided_to_the_end
// CHECK-SAME: (%[[INPUT:.+]]: tensor<10xf32>)
// CHECK-NEXT: %[[SLICE:.+]] = stablehlo.slice %[[INPUT]] [1:10:2] : (tensor<10xf32>) -> tensor<5xf32>
// CHECK-NEXT: return %[[SLICE]] : tensor<5xf32>

// -----

// Signed comparison on unsigned ui8 values with the sign bit set (128..131)
// reverses ordering relative to unsigned integer values and must keep gather.
func.func @negative_gather_unsigned_signed_compare(%x: tensor<5xf32>) -> tensor<5xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xui8>
  %c127 = stablehlo.constant dense<127> : tensor<5x1xui8>
  %c128 = stablehlo.constant dense<128> : tensor<5x1xui8>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xui8>
  %shifted = stablehlo.add %iota, %c127 : tensor<5x1xui8>
  %lt = stablehlo.compare LT, %shifted, %c128, SIGNED : (tensor<5x1xui8>, tensor<5x1xui8>) -> tensor<5x1xi1>
  %idx = stablehlo.select %lt, %c1, %iota : tensor<5x1xi1>, tensor<5x1xui8>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5x1xui8>) -> tensor<5xf32>
  return %g : tensor<5xf32>
}

// CHECK-LABEL: func.func @negative_gather_unsigned_signed_compare
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5xf32>)
// CHECK: %[[G:.+]] = "stablehlo.gather"(%[[INPUT]],
// CHECK: return %[[G]] : tensor<5xf32>

// -----

// Unsigned ui64 constant >= 2^63 does not fit in signed int64_t and must keep
// gather.
func.func @negative_gather_ui64_overflow(%x: tensor<5x2xf32>) -> tensor<5x2xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<5x1xui64>
  %big = stablehlo.constant dense<9223372036854775808> : tensor<5x1xui64>
  %idx = stablehlo.minimum %iota, %big : tensor<5x1xui64>
  %g = "stablehlo.gather"(%x, %idx) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 1
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1, 2>
  }> : (tensor<5x2xf32>, tensor<5x1xui64>) -> tensor<5x2xf32>
  return %g : tensor<5x2xf32>
}

// CHECK-LABEL: func.func @negative_gather_ui64_overflow
// CHECK-SAME: (%[[INPUT:.+]]: tensor<5x2xf32>)
// CHECK: %[[G:.+]] = "stablehlo.gather"(%[[INPUT]],
// CHECK: return %[[G]] : tensor<5x2xf32>
