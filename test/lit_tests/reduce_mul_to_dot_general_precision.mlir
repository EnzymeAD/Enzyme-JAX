// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reduce_mul_to_dot_general;split_reduce_add_mul_to_add_dot_general;dot_general_unbatch_broadcast;dot_general_remove_batch_dimensions;dot_general_broadcast_in_dim;dot_general_broadcast_in_dim_sort_dims;dot_general_insert_dim_contraction_simplification;broadcast_in_dim_op_canon;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reduce_mul_to_dot_general(0);split_reduce_add_mul_to_add_dot_general(0);dot_general_unbatch_broadcast;dot_general_remove_batch_dimensions;dot_general_broadcast_in_dim;dot_general_broadcast_in_dim_sort_dims;dot_general_insert_dim_contraction_simplification;broadcast_in_dim_op_canon;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reduce_mul_to_dot_general(1);split_reduce_add_mul_to_add_dot_general(1);dot_general_unbatch_broadcast;dot_general_remove_batch_dimensions;dot_general_broadcast_in_dim;dot_general_broadcast_in_dim_sort_dims;dot_general_insert_dim_contraction_simplification;broadcast_in_dim_op_canon;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=HIGH
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reduce_mul_to_dot_general(2);split_reduce_add_mul_to_add_dot_general(2);dot_general_unbatch_broadcast;dot_general_remove_batch_dimensions;dot_general_broadcast_in_dim;dot_general_broadcast_in_dim_sort_dims;dot_general_insert_dim_contraction_simplification;broadcast_in_dim_op_canon;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=HIGHEST
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="dot_general_precision=1" %s | FileCheck %s --check-prefix=HIGH
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="dot_general_precision=2" %s | FileCheck %s --check-prefix=HIGHEST

// A * B written as sum(reshape(A, 256, 256, 1) .* reshape(B, 1, 256, 256); dims = 2)
func.func @reduce_mul(%arg0: tensor<256x256xf32>, %arg1: tensor<256x256xf32>) -> tensor<256x256xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<256x256xf32>) -> tensor<256x256x256xf32>
  %1 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2] : (tensor<256x256xf32>) -> tensor<256x256x256xf32>
  %2 = stablehlo.multiply %0, %1 : tensor<256x256x256xf32>
  %3 = stablehlo.reduce(%2 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<256x256x256xf32>, tensor<f32>) -> tensor<256x256xf32>
  return %3 : tensor<256x256xf32>
}

// DEFAULT-LABEL: func.func @reduce_mul
// DEFAULT:       stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<256x256xf32>, tensor<256x256xf32>) -> tensor<256x256xf32>

// HIGH-LABEL: func.func @reduce_mul
// HIGH:       stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGH] : (tensor<256x256xf32>, tensor<256x256xf32>) -> tensor<256x256xf32>

// HIGHEST-LABEL: func.func @reduce_mul
// HIGHEST:       stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<256x256xf32>, tensor<256x256xf32>) -> tensor<256x256xf32>

func.func @split_reduce_add_mul(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>, %arg2: tensor<64x64xf32>, %arg3: tensor<64x64xf32>) -> tensor<64x64xf32> {
  %cst = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [0, 1] : (tensor<64x64xf32>) -> tensor<64x64x64xf32>
  %1 = stablehlo.broadcast_in_dim %arg1, dims = [1, 2] : (tensor<64x64xf32>) -> tensor<64x64x64xf32>
  %2 = stablehlo.multiply %0, %1 : tensor<64x64x64xf32>
  %3 = stablehlo.broadcast_in_dim %arg2, dims = [0, 1] : (tensor<64x64xf32>) -> tensor<64x64x64xf32>
  %4 = stablehlo.broadcast_in_dim %arg3, dims = [1, 2] : (tensor<64x64xf32>) -> tensor<64x64x64xf32>
  %5 = stablehlo.multiply %3, %4 : tensor<64x64x64xf32>
  %6 = stablehlo.add %2, %5 : tensor<64x64x64xf32>
  %7 = stablehlo.reduce(%6 init: %cst) applies stablehlo.add across dimensions = [1] : (tensor<64x64x64xf32>, tensor<f32>) -> tensor<64x64xf32>
  return %7 : tensor<64x64xf32>
}

// DEFAULT-LABEL: func.func @split_reduce_add_mul
// DEFAULT:       stablehlo.dot_general
// DEFAULT-NOT:   precision =
// DEFAULT:       stablehlo.dot_general
// DEFAULT-NOT:   precision =

// HIGH-LABEL: func.func @split_reduce_add_mul
// HIGH:       stablehlo.dot_general {{.*}} precision = [HIGH, HIGH]
// HIGH:       stablehlo.dot_general {{.*}} precision = [HIGH, HIGH]

// HIGHEST-LABEL: func.func @split_reduce_add_mul
// HIGHEST:       stablehlo.dot_general {{.*}} precision = [HIGHEST, HIGHEST]
// HIGHEST:       stablehlo.dot_general {{.*}} precision = [HIGHEST, HIGHEST]
