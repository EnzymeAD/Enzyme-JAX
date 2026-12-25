// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=transpose_dot_reorder;cse_dot_general_transposed" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

func.func @swap_asymmetric_precision(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> tensor<16x4xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [HIGH, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x16xf32>) -> tensor<16x4xf32>
  return %1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @swap_asymmetric_precision
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], precision = [HIGHEST, HIGH] : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0 : tensor<16x4xf32>

func.func @swap_asymmetric_precision_convert(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> tensor<16x4xf64> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [DEFAULT, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.convert %0 : (tensor<4x16xf32>) -> tensor<4x16xf64>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<4x16xf64>) -> tensor<16x4xf64>
  return %2 : tensor<16x4xf64>
}

// CHECK-LABEL: func.func @swap_asymmetric_precision_convert
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], precision = [HIGHEST, DEFAULT] : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    %1 = stablehlo.convert %0 : (tensor<16x4xf32>) -> tensor<16x4xf64>
// CHECK-NEXT:    return %1 : tensor<16x4xf64>

func.func @swap_asymmetric_algorithm(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> tensor<16x4xf32> {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x16xf32>) -> tensor<16x4xf32>
  return %1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @swap_asymmetric_algorithm
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E5M2, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0 : tensor<16x4xf32>

func.func @cse_swapped_matching_precision(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> (tensor<4x16xf32>, tensor<16x4xf32>) {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [HIGH, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.dot_general %rhs, %lhs, contracting_dims = [0] x [1], precision = [HIGHEST, HIGH] : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
  return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>
}

// CHECK-LABEL: func.func @cse_swapped_matching_precision
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// CHECK-NEXT:    %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x16xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>

func.func @cse_swapped_mismatched_precision(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> (tensor<4x16xf32>, tensor<16x4xf32>) {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], precision = [HIGH, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.dot_general %rhs, %lhs, contracting_dims = [0] x [1], precision = [HIGH, HIGHEST] : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
  return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>
}

// CHECK-LABEL: func.func @cse_swapped_mismatched_precision
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// CHECK-NEXT:    %1 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], precision = [HIGH, HIGHEST] : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>

func.func @cse_swapped_matching_algorithm(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> (tensor<4x16xf32>, tensor<16x4xf32>) {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.dot_general %rhs, %lhs, contracting_dims = [0] x [1], algorithm = <lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E5M2, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
  return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>
}

// CHECK-LABEL: func.func @cse_swapped_matching_algorithm
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// CHECK-NEXT:    %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<4x16xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>

func.func @cse_swapped_mismatched_algorithm(%lhs: tensor<4x8xf32>, %rhs: tensor<8x16xf32>) -> (tensor<4x16xf32>, tensor<16x4xf32>) {
  %0 = stablehlo.dot_general %lhs, %rhs, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %1 = stablehlo.dot_general %rhs, %lhs, contracting_dims = [0] x [1], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
  return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>
}

// CHECK-LABEL: func.func @cse_swapped_mismatched_algorithm
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// CHECK-NEXT:    %1 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [0] x [1], algorithm = <lhs_precision_type = f8E5M2, rhs_precision_type = f8E4M3FN, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<8x16xf32>, tensor<4x8xf32>) -> tensor<16x4xf32>
// CHECK-NEXT:    return %0, %1 : tensor<4x16xf32>, tensor<16x4xf32>
