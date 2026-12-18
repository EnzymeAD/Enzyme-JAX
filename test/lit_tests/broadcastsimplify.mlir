// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s

func.func @r(%5017: tensor<1xf32>) -> tensor<1x3056xf32> {
  %5028 = stablehlo.broadcast_in_dim %5017, dims = [1] : (tensor<1xf32>) -> tensor<1x3056xf32> 
  return %5028 : tensor<1x3056xf32>
}

// CHECK:  func.func @r(%arg0: tensor<1xf32>) -> tensor<1x3056xf32> {
// CHECK-NEXT:    %0 = stablehlo.broadcast_in_dim %arg0, dims = [0] : (tensor<1xf32>) -> tensor<1x3056xf32>
// CHECK-NEXT:    return %0 : tensor<1x3056xf32>
// CHECK-NEXT:  }

sdy.mesh @mesh = <["x"=2, "y"=2]>

// A broadcast too large to fold into a constant drops the dimension that its
// constant operand does not vary along, and keeps its sdy.sharding.
func.func @invariant_dim() -> tensor<4x2x512xi64> {
  %c = stablehlo.constant dense<[[10, 10], [10, 10], [20, 20], [35, 35]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4x2xi64>) -> tensor<4x2x512xi64>
  return %b : tensor<4x2x512xi64>
}
// CHECK-LABEL: func.func @invariant_dim()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}, {"y"}]>]>} : (tensor<4xi64>) -> tensor<4x2x512xi64>
// CHECK-NEXT:    return %[[B]]

// Dropping an outer invariant dimension with permuted broadcast dimensions.
func.func @invariant_outer_dim_permuted() -> tensor<4x512x2xi64> {
  %c = stablehlo.constant dense<[[10, 10, 20, 35], [10, 10, 20, 35]]> : tensor<2x4xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [2, 0] : (tensor<2x4xi64>) -> tensor<4x512x2xi64>
  return %b : tensor<4x512x2xi64>
}
// CHECK-LABEL: func.func @invariant_outer_dim_permuted()
// CHECK-NEXT:    %[[C:.+]] = stablehlo.constant dense<[10, 10, 20, 35]> : tensor<4xi64>
// CHECK-NEXT:    %[[B:.+]] = stablehlo.broadcast_in_dim %[[C]], dims = [0] : (tensor<4xi64>) -> tensor<4x512x2xi64>
// CHECK-NEXT:    return %[[B]]

// Negative test: the elements vary along both dimensions.
func.func @no_invariant_dim() -> tensor<4x2x512xi64> {
  %c = stablehlo.constant dense<[[10, 11], [10, 11], [20, 21], [35, 36]]> : tensor<4x2xi64>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x512xi64>
  return %b : tensor<4x2x512xi64>
}
// CHECK-LABEL: func.func @no_invariant_dim()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<4x2xi64>) -> tensor<4x2x512xi64>

// Negative test: only integer constants drop dimensions.
func.func @invariant_dim_float() -> tensor<4x2x512xf32> {
  %c = stablehlo.constant dense<[[1.0, 1.0], [1.0, 1.0], [2.0, 2.0], [3.5, 3.5]]> : tensor<4x2xf32>
  %b = stablehlo.broadcast_in_dim %c, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x512xf32>
  return %b : tensor<4x2x512xf32>
}
// CHECK-LABEL: func.func @invariant_dim_float()
// CHECK:         stablehlo.broadcast_in_dim %{{.+}}, dims = [0, 1] : (tensor<4x2xf32>) -> tensor<4x2x512xf32>

