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
