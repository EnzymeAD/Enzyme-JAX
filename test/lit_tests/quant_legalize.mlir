// RUN: enzymexlamlir-opt --pass-pipeline='builtin.module(func.func(stablehlo-legalize-qdq-to-quantized-op,stablehlo-legalize-quant-to-math,chlo-legalize-to-stablehlo,canonicalize))' --split-input-file %s | FileCheck %s

// Test per-tensor i8 uniform_quantize and uniform_dequantize.
// CHECK-LABEL: func.func @qdq_per_tensor_i8
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.round_nearest_even
// CHECK: stablehlo.convert {{.*}} : (tensor<4x8xf32>) -> tensor<4x8xi8>
// CHECK: stablehlo.convert {{.*}} : (tensor<4x8xi8>) -> tensor<4x8xi32>
// CHECK: return {{.*}} : tensor<4x8xf32>
func.func @qdq_per_tensor_i8(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x8xf32>) -> tensor<4x8x!quant.uniform<i8:f32, 2.500000e-01:3>>
  %1 = stablehlo.uniform_dequantize %0 : (tensor<4x8x!quant.uniform<i8:f32, 2.500000e-01:3>>) -> tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

// Test per-axis i8 uniform_quantize and uniform_dequantize.
// CHECK-LABEL: func.func @qdq_per_axis_i8
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.convert {{.*}} : (tensor<4x2xf32>) -> tensor<4x2xi8>
// CHECK: stablehlo.convert {{.*}} : (tensor<4x2xi8>) -> tensor<4x2xi32>
// CHECK: return {{.*}} : tensor<4x2xf32>
func.func @qdq_per_axis_i8(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x2xf32>) -> tensor<4x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>
  %1 = stablehlo.uniform_dequantize %0 : (tensor<4x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<4x2xf32>
  return %1 : tensor<4x2xf32>
}

// -----

// Test per-tensor i4 uniform_quantize and uniform_dequantize.
// CHECK-LABEL: func.func @qdq_per_tensor_i4
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.convert {{.*}} : (tensor<4x8xf32>) -> tensor<4x8xi4>
// CHECK: stablehlo.convert {{.*}} : (tensor<4x8xi4>) -> tensor<4x8xi32>
// CHECK: return {{.*}} : tensor<4x8xf32>
func.func @qdq_per_tensor_i4(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x8xf32>) -> tensor<4x8x!quant.uniform<i4:f32, 5.000000e-01:1>>
  %1 = stablehlo.uniform_dequantize %0 : (tensor<4x8x!quant.uniform<i4:f32, 5.000000e-01:1>>) -> tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

// Test per-axis i4 uniform_quantize and uniform_dequantize.
// CHECK-LABEL: func.func @qdq_per_axis_i4
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.convert {{.*}} : (tensor<4x2xf32>) -> tensor<4x2xi4>
// CHECK: stablehlo.convert {{.*}} : (tensor<4x2xi4>) -> tensor<4x2xi32>
// CHECK: return {{.*}} : tensor<4x2xf32>
func.func @qdq_per_axis_i4(%arg0: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %0 = stablehlo.uniform_quantize %arg0 : (tensor<4x2xf32>) -> tensor<4x2x!quant.uniform<i4:f32:1, {2.500000e-01:-1, 5.000000e-01:2}>>
  %1 = stablehlo.uniform_dequantize %0 : (tensor<4x2x!quant.uniform<i4:f32:1, {2.500000e-01:-1, 5.000000e-01:2}>>) -> tensor<4x2xf32>
  return %1 : tensor<4x2xf32>
}

// -----

// Test full-quantized i8 dot_general via QDQ fusion + lowering to integer dot_general.
// CHECK-LABEL: func.func @dot_general_qdq_i8
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi8>, %[[ARG1:.*]]: tensor<8x16xi8>) -> tensor<4x16xi8>
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.dot_general %[[ARG0]], %[[ARG1]], contracting_dims = [1] x [0] : (tensor<4x8xi8>, tensor<8x16xi8>) -> tensor<4x16xi32>
// CHECK: stablehlo.convert {{.*}} : (tensor<4x16xi32>) -> tensor<4x16xi8>
func.func @dot_general_qdq_i8(
    %arg0: tensor<4x8x!quant.uniform<i8:f32, 1.000000e-01:0>>,
    %arg1: tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01:0>>) -> tensor<4x16x!quant.uniform<i8:f32, 5.000000e-01:0>> {
  %0 = stablehlo.uniform_dequantize %arg0 : (tensor<4x8x!quant.uniform<i8:f32, 1.000000e-01:0>>) -> tensor<4x8xf32>
  %1 = stablehlo.uniform_dequantize %arg1 : (tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01:0>>) -> tensor<8x16xf32>
  %2 = stablehlo.dot_general %0, %1, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  %3 = stablehlo.uniform_quantize %2 : (tensor<4x16xf32>) -> tensor<4x16x!quant.uniform<i8:f32, 5.000000e-01:0>>
  return %3 : tensor<4x16x!quant.uniform<i8:f32, 5.000000e-01:0>>
}

// -----

// Test full-quantized i4 dot_general lowered to integer dot_general.
// CHECK-LABEL: func.func @dot_general_quant_i4
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xi4>, %[[ARG1:.*]]: tensor<8x16xi4>) -> tensor<4x16xi32>
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.dot_general %[[ARG0]], %[[ARG1]], contracting_dims = [1] x [0] : (tensor<4x8xi4>, tensor<8x16xi4>) -> tensor<4x16xi32>
// CHECK: return {{.*}} : tensor<4x16xi32>
func.func @dot_general_quant_i4(
    %arg0: tensor<4x8x!quant.uniform<i4:f32, 1.000000e+00:0>>,
    %arg1: tensor<8x16x!quant.uniform<i4:f32, 1.000000e+00:0>>) -> tensor<4x16x!quant.uniform<i32:f32, 1.000000e+00:0>> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<4x8x!quant.uniform<i4:f32, 1.000000e+00:0>>,
       tensor<8x16x!quant.uniform<i4:f32, 1.000000e+00:0>>)
    -> tensor<4x16x!quant.uniform<i32:f32, 1.000000e+00:0>>
  return %0 : tensor<4x16x!quant.uniform<i32:f32, 1.000000e+00:0>>
}

// -----

// Test hybrid / weight-only i8 per-axis dot_general.
// CHECK-LABEL: func.func @dot_general_hybrid_per_axis_i8
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xf32>, %[[ARG1:.*]]: tensor<8x2xi8>) -> tensor<4x2xf32>
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.optimization_barrier %[[ARG1]] : tensor<8x2xi8>
// CHECK: stablehlo.convert {{.*}} : (tensor<8x2xi8>) -> tensor<8x2xf32>
// CHECK: stablehlo.dot_general %[[ARG0]], {{.*}}, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x2xf32>) -> tensor<4x2xf32>
func.func @dot_general_hybrid_per_axis_i8(
    %arg0: tensor<4x8xf32>,
    %arg1: tensor<8x2x!quant.uniform<i8:f32:1, {2.500000e-01:0, 5.000000e-01:0}>>) -> tensor<4x2xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<4x8xf32>,
       tensor<8x2x!quant.uniform<i8:f32:1, {2.500000e-01:0, 5.000000e-01:0}>>)
    -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}

// -----

// Test hybrid / weight-only i4 per-axis dot_general.
// CHECK-LABEL: func.func @dot_general_hybrid_per_axis_i4
// CHECK-SAME: (%[[ARG0:.*]]: tensor<4x8xf32>, %[[ARG1:.*]]: tensor<8x2xi4>) -> tensor<4x2xf32>
// CHECK-NOT: !quant.uniform
// CHECK-NOT: stablehlo.uniform_quantize
// CHECK-NOT: stablehlo.uniform_dequantize
// CHECK: stablehlo.optimization_barrier %[[ARG1]] : tensor<8x2xi4>
// CHECK: stablehlo.convert {{.*}} : (tensor<8x2xi4>) -> tensor<8x2xf32>
// CHECK: stablehlo.dot_general %[[ARG0]], {{.*}}, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x2xf32>) -> tensor<4x2xf32>
func.func @dot_general_hybrid_per_axis_i4(
    %arg0: tensor<4x8xf32>,
    %arg1: tensor<8x2x!quant.uniform<i4:f32:1, {1.250000e-01:0, 2.500000e-01:0}>>) -> tensor<4x2xf32> {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0]
    : (tensor<4x8xf32>,
       tensor<8x2x!quant.uniform<i4:f32:1, {1.250000e-01:0, 2.500000e-01:0}>>)
    -> tensor<4x2xf32>
  return %0 : tensor<4x2xf32>
}
