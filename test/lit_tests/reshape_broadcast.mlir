// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s

module @reactant_kernel_... attributes {mhlo.num_partitions = 1 : i64, mhlo.num_replicas = 1 : i64} {
  func.func @main(%arg0: tensor<512x1024x256xf32> {enzymexla.memory_effects = [], tf.aliasing_output = 0 : i32}, %arg1: tensor<512x512xf32> {enzymexla.memory_effects = []}) -> tensor<512x1024x256xf32> attributes {enzymexla.memory_effects = []} {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [1] : (tensor<512x1024x256xf32>, tensor<512x512xf32>) -> tensor<1024x256x512xf32>

    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1, 3] : (tensor<1024x256x512xf32>) -> tensor<1x256x1024x512xf32>
    %2 = stablehlo.reshape %1 : (tensor<1x256x1024x512xf32>) -> tensor<256x1024x512x1xf32>

    // %2 = stablehlo.broadcast_in_dim %0, dims = [1, 0, 2] : (tensor<1024x256x512xf32>) -> tensor<256x1024x512x1xf32>

    %3 = stablehlo.transpose %2, dims = [2, 1, 0, 3] : (tensor<256x1024x512x1xf32>) -> tensor<512x1024x256x1xf32>
    %4 = stablehlo.reshape %3 : (tensor<512x1024x256x1xf32>) -> tensor<512x1024x256xf32>
    return %4 : tensor<512x1024x256xf32>
  }
}

// CHECK:  func.func @main(%arg0: tensor<512x1024x256xf32> {enzymexla.memory_effects = [], tf.aliasing_output = 0 : i32}, %arg1: tensor<512x512xf32> {enzymexla.memory_effects = []}) -> tensor<512x1024x256xf32> attributes {enzymexla.memory_effects = []} {
// CHECK-NEXT:    %0 = stablehlo.dot_general %arg1, %arg0, contracting_dims = [1] x [0] : (tensor<512x512xf32>, tensor<512x1024x256xf32>) -> tensor<512x1024x256xf32>
// CHECK-NEXT:    return %0 : tensor<512x1024x256xf32>
// CHECK-NEXT:  }

// The broadcast has another user: a view, so the reshape of it still
// becomes a broadcast of the operand.
func.func @other_user(%x: tensor<8x432x4xf32>) -> (tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>) {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0, 2, 1] : (tensor<8x432x4xf32>) -> tensor<8x4x432x1xf32>
  %1 = stablehlo.reshape %0 : (tensor<8x4x432x1xf32>) -> tensor<1x8x4x432xf32>
  return %1, %0 : tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>
}

// CHECK-LABEL: func.func @other_user(
// CHECK-SAME: %[[X:[^ ,:)]+]]: tensor<8x432x4xf32>) -> (tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>) {
// CHECK-NEXT: %[[B:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[X]], dims = [0, 2, 1] : (tensor<8x432x4xf32>) -> tensor<8x4x432x1xf32>
// CHECK-NEXT: %[[R:[^ ,:)]+]] = stablehlo.broadcast_in_dim %[[X]], dims = [1, 3, 2] : (tensor<8x432x4xf32>) -> tensor<1x8x4x432xf32>
// CHECK-NEXT: return %[[R]], %[[B]] : tensor<1x8x4x432xf32>, tensor<8x4x432x1xf32>
// CHECK-NEXT: }

// Negative test: quantized constants must not trigger ReshapeBroadcast
// constant-dim reduction (DenseElementsAttr storage type differs from result).
func.func @quantized_const_kept() -> tensor<2x1024x!quant.uniform<i8:f32, 1.000000e-01:0>> {
  %c = stablehlo.constant() <{value = dense<[[1, 1], [2, 2]]> : tensor<2x2xi8>}> : () -> tensor<2x2x!quant.uniform<i8:f32, 1.000000e-01:0>>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<2x2x!quant.uniform<i8:f32, 1.000000e-01:0>>) -> tensor<2x2x512x!quant.uniform<i8:f32, 1.000000e-01:0>>
  %r = stablehlo.reshape %b : (tensor<2x2x512x!quant.uniform<i8:f32, 1.000000e-01:0>>) -> tensor<2x1024x!quant.uniform<i8:f32, 1.000000e-01:0>>
  return %r : tensor<2x1024x!quant.uniform<i8:f32, 1.000000e-01:0>>
}
// CHECK-LABEL: func.func @quantized_const_kept()
// CHECK:         stablehlo.reshape

// Negative test: per-axis quantized tensors must not be rewritten by
// ReshapeBroadcast regrouping.
func.func @per_axis_quantized_kept(%x: tensor<1x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<1x1x2x4x!quant.uniform<i8:f32:2, {1.000000e-01:0, 2.000000e-01:1}>> {
  %b = stablehlo.broadcast_in_dim %x, dims = [0, 1] : (tensor<1x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<1x2x2x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>
  %r = stablehlo.reshape %b : (tensor<1x2x2x2x!quant.uniform<i8:f32:1, {1.000000e-01:0, 2.000000e-01:1}>>) -> tensor<1x1x2x4x!quant.uniform<i8:f32:2, {1.000000e-01:0, 2.000000e-01:1}>>
  return %r : tensor<1x1x2x4x!quant.uniform<i8:f32:2, {1.000000e-01:0, 2.000000e-01:1}>>
}
// CHECK-LABEL: func.func @per_axis_quantized_kept(
// CHECK:         stablehlo.reshape
