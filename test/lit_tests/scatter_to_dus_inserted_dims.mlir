// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_to_dynamic_update_slice" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// In-bounds constant window scatter with non-empty inserted_window_dims folds
// to reshape + dynamic_update_slice.
func.func @scatter_inserted_dims_inbounds(%dst: tensor<16x4xf64>, %upd: tensor<16xf64>) -> tensor<16x4xf64> {
  %idx = stablehlo.constant dense<2> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<16x4xf64>, tensor<1xi64>, tensor<16xf64>) -> tensor<16x4xf64>
  return %0 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @scatter_inserted_dims_inbounds
// CHECK-SAME: (%[[DST:.*]]: tensor<16x4xf64>, %[[UPD:.*]]: tensor<16xf64>)
// CHECK-NOT: stablehlo.scatter
// CHECK-DAG: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[R:.*]] = stablehlo.reshape %[[UPD]] : (tensor<16xf64>) -> tensor<16x1xf64>
// CHECK: stablehlo.dynamic_update_slice %[[DST]], %[[R]], %[[C0]], %[[C2]] : (tensor<16x4xf64>, tensor<16x1xf64>, tensor<i64>, tensor<i64>) -> tensor<16x4xf64>

// -----

// Non-splat multi-dimensional constant indices with inserted_window_dims.
func.func @scatter_nonsplat_inserted_dims(%dst: tensor<5x16x6xf64>, %upd: tensor<16xf64>) -> tensor<5x16x6xf64> {
  %idx = stablehlo.constant dense<[1, 4]> : tensor<2xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [0, 2],
      scatter_dims_to_operand_dims = [0, 2]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<5x16x6xf64>, tensor<2xi64>, tensor<16xf64>) -> tensor<5x16x6xf64>
  return %0 : tensor<5x16x6xf64>
}

// CHECK-LABEL: func.func @scatter_nonsplat_inserted_dims
// CHECK-SAME: (%[[DST:.*]]: tensor<5x16x6xf64>, %[[UPD:.*]]: tensor<16xf64>)
// CHECK-NOT: stablehlo.scatter
// CHECK-DAG: %[[C1:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C4:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK: %[[R:.*]] = stablehlo.reshape %[[UPD]] : (tensor<16xf64>) -> tensor<1x16x1xf64>
// CHECK: stablehlo.dynamic_update_slice %[[DST]], %[[R]], %[[C1]], %[[C0]], %[[C4]] : (tensor<5x16x6xf64>, tensor<1x16x1xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<5x16x6xf64>

// -----

// Out-of-bounds constant scatter must NOT fold to dynamic_update_slice
// (scatter drops OOB updates whereas dynamic_update_slice clamps them).
func.func @scatter_inserted_dims_oob_bails(%dst: tensor<16x4xf64>, %upd: tensor<16xf64>) -> tensor<16x4xf64> {
  %idx = stablehlo.constant dense<4> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<16x4xf64>, tensor<1xi64>, tensor<16xf64>) -> tensor<16x4xf64>
  return %0 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @scatter_inserted_dims_oob_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// A negative constant index is out of bounds as well.
func.func @scatter_negative_index_bails(%dst: tensor<16x4xf64>, %upd: tensor<16xf64>) -> tensor<16x4xf64> {
  %idx = stablehlo.constant dense<-1> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<16x4xf64>, tensor<1xi64>, tensor<16xf64>) -> tensor<16x4xf64>
  return %0 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @scatter_negative_index_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// With no inserted dimension either, a window that reaches past the end of
// the input stays a scatter: rows 3 and 4 of 4.
func.func @scatter_window_oob_bails(%dst: tensor<4x4xf64>, %upd: tensor<2x2xf64>) -> tensor<4x4xf64> {
  %idx = stablehlo.constant dense<3> : tensor<2xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<4x4xf64>, tensor<2xi64>, tensor<2x2xf64>) -> tensor<4x4xf64>
  return %0 : tensor<4x4xf64>
}

// CHECK-LABEL: func.func @scatter_window_oob_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// The same window two rows up is within the input.
func.func @scatter_window_inbounds(%dst: tensor<4x4xf64>, %upd: tensor<2x2xf64>) -> tensor<4x4xf64> {
  %idx = stablehlo.constant dense<2> : tensor<2xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0, 1],
      scatter_dims_to_operand_dims = [0, 1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<4x4xf64>, tensor<2xi64>, tensor<2x2xf64>) -> tensor<4x4xf64>
  return %0 : tensor<4x4xf64>
}

// CHECK-LABEL: func.func @scatter_window_inbounds
// CHECK-SAME: (%[[DST:.*]]: tensor<4x4xf64>, %[[UPD:.*]]: tensor<2x2xf64>)
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[C2:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %[[DST]], %[[UPD]], %[[C2]], %[[C2]] : (tensor<4x4xf64>, tensor<2x2xf64>, tensor<i64>, tensor<i64>) -> tensor<4x4xf64>

// -----

// Narrow signed i8 index against a dimension > 128 must not suffer APInt
// truncation of maxStart.
func.func @scatter_narrow_i8_large_dim(%dst: tensor<200xf64>, %upd: tensor<f64>) -> tensor<200xf64> {
  %idx = stablehlo.constant dense<5> : tensor<1xi8>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<200xf64>, tensor<1xi8>, tensor<f64>) -> tensor<200xf64>
  return %0 : tensor<200xf64>
}

// CHECK-LABEL: func.func @scatter_narrow_i8_large_dim
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[C5:.*]] = stablehlo.constant dense<5> : tensor<i8>
// CHECK: %[[R:.*]] = stablehlo.reshape %arg1 : (tensor<f64>) -> tensor<1xf64>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[R]], %[[C5]] : (tensor<200xf64>, tensor<1xf64>, tensor<i8>) -> tensor<200xf64>

// -----

// Unsigned ui8 index >= 128 is positive and in bounds when < dimSize.
func.func @scatter_unsigned_ui8_inbounds(%dst: tensor<256xf64>, %upd: tensor<f64>) -> tensor<256xf64> {
  %idx = stablehlo.constant dense<200> : tensor<1xui8>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<256xf64>, tensor<1xui8>, tensor<f64>) -> tensor<256xf64>
  return %0 : tensor<256xf64>
}

// CHECK-LABEL: func.func @scatter_unsigned_ui8_inbounds
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[C200:.*]] = stablehlo.constant dense<200> : tensor<ui8>
// CHECK: %[[R:.*]] = stablehlo.reshape %arg1 : (tensor<f64>) -> tensor<1xf64>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[R]], %[[C200]] : (tensor<256xf64>, tensor<1xf64>, tensor<ui8>) -> tensor<256xf64>

// -----

// Unsigned ui8 index out of bounds must bail.
func.func @scatter_unsigned_ui8_oob_bails(%dst: tensor<100xf64>, %upd: tensor<f64>) -> tensor<100xf64> {
  %idx = stablehlo.constant dense<200> : tensor<1xui8>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<100xf64>, tensor<1xui8>, tensor<f64>) -> tensor<100xf64>
  return %0 : tensor<100xf64>
}

// CHECK-LABEL: func.func @scatter_unsigned_ui8_oob_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// Dynamic input shape must bail rather than subtracting kDynamic.
func.func @scatter_dynamic_shape_bails(%dst: tensor<?x4xf64>, %upd: tensor<?xf64>) -> tensor<?x4xf64> {
  %idx = stablehlo.constant dense<2> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<?x4xf64>, tensor<1xi64>, tensor<?xf64>) -> tensor<?x4xf64>
  return %0 : tensor<?x4xf64>
}

// CHECK-LABEL: func.func @scatter_dynamic_shape_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// ConstantSetindex with inserted_window_dims creates a constant window directly.
func.func @scatter_constant_setindex(%dst: tensor<16x4xf64>, %upd: tensor<16xf64>) -> tensor<16x4xf64> {
  %idx = stablehlo.constant dense<1> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    %c = stablehlo.constant dense<3.500000e+00> : tensor<f64>
    stablehlo.return %c : tensor<f64>
  }) : (tensor<16x4xf64>, tensor<1xi64>, tensor<16xf64>) -> tensor<16x4xf64>
  return %0 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @scatter_constant_setindex
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[CST:.*]] = stablehlo.constant dense<3.500000e+00> : tensor<16x1xf64>
// CHECK: %[[C0:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[C1:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CST]], %[[C0]], %[[C1]] : (tensor<16x4xf64>, tensor<16x1xf64>, tensor<i64>, tensor<i64>) -> tensor<16x4xf64>

// -----

// Sharding on the scatter is preserved on the resulting dynamic_update_slice.
sdy.mesh @mesh = <["x"=2]>
func.func @scatter_preserves_sharding(%dst: tensor<16x4xf64>, %upd: tensor<16xf64>) -> tensor<16x4xf64> {
  %idx = stablehlo.constant dense<2> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf64>, tensor<1xi64>, tensor<16xf64>) -> tensor<16x4xf64>
  return %0 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @scatter_preserves_sharding
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice
// CHECK-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>

// -----

// Inserted window dim on a size-0 input dim not listed in
// scatter_dims_to_operand_dims is a valid no-op scatter, but would produce an
// invalid size-1 update into a size-0 dim in dynamic_update_slice.
func.func @scatter_zero_dim_unindexed_bails(%dst: tensor<0x4xf64>, %upd: tensor<4xf64>) -> tensor<0x4xf64> {
  %idx = stablehlo.constant dense<[0]> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<0x4xf64>, tensor<1xi64>, tensor<4xf64>) -> tensor<0x4xf64>
  return %0 : tensor<0x4xf64>
}

// CHECK-LABEL: func.func @scatter_zero_dim_unindexed_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// Mixed promotable element types (f16 update into f32 input) are valid for
// scatter but violate dynamic_update_slice AllElementTypesMatch.
func.func @scatter_mixed_eltype_setindex_bails(%dst: tensor<16x4xf32>, %upd: tensor<16xf16>) -> tensor<16x4xf32> {
  %idx = stablehlo.constant dense<2> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<1xi64>, tensor<16xf16>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @scatter_mixed_eltype_setindex_bails
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: "stablehlo.scatter"

// -----

// ConstantSetindex with mixed update element type uses input's element type
// (matching the constant reducer return type) instead of crashing.
func.func @scatter_mixed_eltype_const(%dst: tensor<16x4xf32>, %upd: tensor<16xf16>) -> tensor<16x4xf32> {
  %idx = stablehlo.constant dense<2> : tensor<1xi64>
  %0 = "stablehlo.scatter"(%dst, %idx, %upd) <{
    indices_are_sorted = false,
    scatter_dimension_numbers = #stablehlo.scatter<
      update_window_dims = [0],
      inserted_window_dims = [1],
      scatter_dims_to_operand_dims = [1]>,
    unique_indices = true
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = stablehlo.constant dense<3.500000e+00> : tensor<f32>
    stablehlo.return %c : tensor<f32>
  }) : (tensor<16x4xf32>, tensor<1xi64>, tensor<16xf16>) -> tensor<16x4xf32>
  return %0 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @scatter_mixed_eltype_const
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[CST:.*]] = stablehlo.constant dense<3.500000e+00> : tensor<16x1xf32>
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[CST]], %{{.*}}, %{{.*}} : (tensor<16x4xf32>, tensor<16x1xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
