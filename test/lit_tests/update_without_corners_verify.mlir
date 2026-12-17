// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// Valid static and dynamic shapes (no error expected).
func.func @valid_static(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @valid_dynamic(%operand: tensor<?x?x6xf32>, %update: tensor<?x?x6xf32>) -> tensor<?x?x6xf32> {
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 1 : i64, x1 = 1 : i64, x2 = 5 : i64,
    dimensionY = 2 : i64, y1 = 2 : i64, y2 = 4 : i64
  }> : (tensor<?x?x6xf32>, tensor<?x?x6xf32>) -> tensor<?x?x6xf32>
  return %res : tensor<?x?x6xf32>
}

// -----

func.func @negative_mismatched_update_shape(%operand: tensor<4x4xf32>, %update: tensor<2x2xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{failed to verify that all of {operand, update, result} have same type}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<2x2xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_mismatched_dynamic_static(%operand: tensor<4x6x8xf32>, %update: tensor<?x6x8xf32>) -> tensor<4x6x8xf32> {
  // expected-error @+1 {{failed to verify that all of {operand, update, result} have same type}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 1 : i64, x1 = 1 : i64, x2 = 5 : i64,
    dimensionY = 2 : i64, y1 = 2 : i64, y2 = 6 : i64
  }> : (tensor<4x6x8xf32>, tensor<?x6x8xf32>) -> tensor<4x6x8xf32>
  return %res : tensor<4x6x8xf32>
}

// -----

func.func @negative_mismatched_element_type(%operand: tensor<4x4xf32>, %update: tensor<4x4xf64>) -> tensor<4x4xf32> {
  // expected-error @+1 {{failed to verify that all of {operand, update, result} have same type}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf64>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_mismatched_result_type(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<2x2xf32> {
  // expected-error @+1 {{failed to verify that all of {operand, update, result} have same type}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<2x2xf32>
  return %res : tensor<2x2xf32>
}

// -----

func.func @negative_dim_x_out_of_bounds(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{dimensionX (-1) out of bounds for tensor of rank 2}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = -1 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_dim_y_out_of_bounds(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{dimensionY (2) out of bounds for tensor of rank 2}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 2 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_dim_order(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{dimensionX (1) must be less than dimensionY (1)}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 1 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_x_bounds_order(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{x bounds [2, 2) must satisfy 0 <= lo < hi}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 2 : i64, x2 = 2 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_x_upper_bound(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{x upper bound 4 must be less than extent 4 along dimension 0}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 4 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 3 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}

// -----

func.func @negative_y_upper_bound(%operand: tensor<4x4xf32>, %update: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-error @+1 {{y upper bound 4 must be less than extent 4 along dimension 1}}
  %res = "enzymexla.update_without_corners"(%operand, %update) <{
    dimensionX = 0 : i64, x1 = 1 : i64, x2 = 3 : i64,
    dimensionY = 1 : i64, y1 = 1 : i64, y2 = 4 : i64
  }> : (tensor<4x4xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
  return %res : tensor<4x4xf32>
}
