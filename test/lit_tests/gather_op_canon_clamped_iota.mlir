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

// Scalar clamp bounds apply to every index component: both axes read
// clamp(1, 2 * iota, 4) = [1, 2, 4, 4].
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

// A slice down to one entry of the index vector selects that component: the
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
