// RUN: enzymexlamlir-opt %s --split-input-file --distributed-sink-collective-glue | FileCheck %s

// A reshape of a gathered tensor moves past unrelated work to just before its consumer.
// CHECK-LABEL: func.func @sink_reshape_to_consumer
// CHECK: %[[GATHERED:.*]] = "stablehlo.all_gather"
// CHECK-NEXT: %[[OTHER:.*]] = stablehlo.exponential
// CHECK-NEXT: %[[GLUE:.*]] = stablehlo.reshape %[[GATHERED]]
// CHECK-NEXT: stablehlo.add %[[GLUE]], %[[OTHER]]
func.func @sink_reshape_to_consumer(%arg0: tensor<2x4xf32>, %arg1: tensor<8x2xf32>) -> tensor<8x2xf32> {
  %0 = "stablehlo.all_gather"(%arg0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<4x4xf32>) -> tensor<8x2xf32>
  %2 = stablehlo.exponential %arg1 : tensor<8x2xf32>
  %3 = stablehlo.add %1, %2 : tensor<8x2xf32>
  return %3 : tensor<8x2xf32>
}

// -----

// A chain of glue moves together and keeps its order.
// CHECK-LABEL: func.func @sink_chain_in_order
// CHECK: "stablehlo.all_gather"
// CHECK-NEXT: stablehlo.exponential
// CHECK-NEXT: stablehlo.reshape
// CHECK-NEXT: stablehlo.transpose
// CHECK-NEXT: stablehlo.add
func.func @sink_chain_in_order(%arg0: tensor<2x4xf32>, %arg1: tensor<2x8xf32>) -> tensor<2x8xf32> {
  %0 = "stablehlo.all_gather"(%arg0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<4x4xf32>) -> tensor<8x2xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<8x2xf32>) -> tensor<2x8xf32>
  %3 = stablehlo.exponential %arg1 : tensor<2x8xf32>
  %4 = stablehlo.add %2, %3 : tensor<2x8xf32>
  return %4 : tensor<2x8xf32>
}

// -----

// Glue on a collective's operand stays, and so does compute on a collective's result (an add).
// CHECK-LABEL: func.func @no_sink_operand_glue_or_result_compute
// CHECK: stablehlo.reshape %arg0
// CHECK-NEXT: "stablehlo.all_gather"
// CHECK-NEXT: stablehlo.add
// CHECK-NEXT: stablehlo.exponential
func.func @no_sink_operand_glue_or_result_compute(%arg0: tensor<4x2xf32>, %arg1: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<4x2xf32>) -> tensor<2x4xf32>
  %1 = "stablehlo.all_gather"(%0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %2 = stablehlo.add %1, %arg1 : tensor<4x4xf32>
  %3 = stablehlo.exponential %arg1 : tensor<4x4xf32>
  return %2, %3 : tensor<4x4xf32>, tensor<4x4xf32>
}

// -----

// A dynamic slice of a gathered tensor sinks though its indices come from elsewhere.
// CHECK-LABEL: func.func @sink_slice_with_indices
// CHECK: "stablehlo.all_gather"
// CHECK: stablehlo.exponential
// CHECK-NEXT: stablehlo.dynamic_slice
// CHECK-NEXT: stablehlo.add
func.func @sink_slice_with_indices(%arg0: tensor<2x4xf32>, %arg1: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = "stablehlo.all_gather"(%arg0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %c = stablehlo.constant dense<0> : tensor<i32>
  %1 = stablehlo.dynamic_slice %0, %c, %c, sizes = [2, 4] : (tensor<4x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x4xf32>
  %2 = stablehlo.exponential %arg1 : tensor<2x4xf32>
  %3 = stablehlo.add %1, %2 : tensor<2x4xf32>
  return %3 : tensor<2x4xf32>
}

// -----

// Inlined kernel compute (it carries distributed.latency) stays, even a reshape.
// CHECK-LABEL: func.func @no_sink_kernel_compute
// CHECK: "stablehlo.all_gather"
// CHECK-NEXT: stablehlo.reshape
// CHECK-NEXT: stablehlo.exponential
func.func @no_sink_kernel_compute(%arg0: tensor<2x4xf32>, %arg1: tensor<8x2xf32>) -> (tensor<8x2xf32>, tensor<8x2xf32>) {
  %0 = "stablehlo.all_gather"(%arg0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %1 = stablehlo.reshape %0 {distributed.latency = 5.0 : f64} : (tensor<4x4xf32>) -> tensor<8x2xf32>
  %2 = stablehlo.exponential %arg1 : tensor<8x2xf32>
  return %1, %2 : tensor<8x2xf32>, tensor<8x2xf32>
}

// -----

// Glue read inside a region sinks to just before the op holding that region.
// CHECK-LABEL: func.func @sink_before_region_user
// CHECK: "stablehlo.all_gather"
// CHECK-NEXT: stablehlo.exponential
// CHECK-NEXT: stablehlo.reshape
// CHECK-NEXT: stablehlo.while
func.func @sink_before_region_user(%arg0: tensor<2x4xf32>, %arg1: tensor<8x2xf32>) -> (tensor<8x2xf32>, tensor<8x2xf32>) {
  %0 = "stablehlo.all_gather"(%arg0) {all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>} : (tensor<2x4xf32>) -> tensor<4x4xf32>
  %1 = stablehlo.reshape %0 : (tensor<4x4xf32>) -> tensor<8x2xf32>
  %2 = stablehlo.exponential %arg1 : tensor<8x2xf32>
  %3 = stablehlo.while(%iter = %2) : tensor<8x2xf32>
    cond {
      %t = stablehlo.constant dense<false> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      %s = stablehlo.add %iter, %1 : tensor<8x2xf32>
      stablehlo.return %s : tensor<8x2xf32>
    }
  return %3, %2 : tensor<8x2xf32>, tensor<8x2xf32>
}
