// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s
module {
  func.func @t1(%arg0: tensor<4x1x3x1xf32>) -> tensor<4x1x3x1xf32> {
    %cst = stablehlo.constant dense<1.000000e+00> : tensor<4x1x3x1xf32>
    %0 = stablehlo.sqrt %arg0 : tensor<4x1x3x1xf32>
    %1 = stablehlo.divide %cst, %0 : tensor<4x1x3x1xf32>
    return %1 : tensor<4x1x3x1xf32>
  }
}

// CHECK:  func.func @t1(%arg0: tensor<4x1x3x1xf32>) -> tensor<4x1x3x1xf32> {
// CHECK-NEXT:    %0 = stablehlo.rsqrt %arg0 : tensor<4x1x3x1xf32>
// CHECK-NEXT:    return %0 : tensor<4x1x3x1xf32>
// CHECK-NEXT:  }

module {
  func.func @t2(%arg0: tensor<4x1x3x1xf32>) -> tensor<4x1x3x1xf32> {
    %cst = stablehlo.constant dense<5.000000e+00> : tensor<4x1x3x1xf32>
    %0 = stablehlo.sqrt %arg0 : tensor<4x1x3x1xf32>
    %1 = stablehlo.divide %cst, %0 : tensor<4x1x3x1xf32>
    return %1 : tensor<4x1x3x1xf32>
  }
}

// CHECK:  func.func @t2(%arg0: tensor<4x1x3x1xf32>) -> tensor<4x1x3x1xf32> {
// CHECK-NEXT:    %cst = stablehlo.constant dense<5.000000e+00> : tensor<4x1x3x1xf32>
// CHECK-NEXT:    %0 = stablehlo.rsqrt %arg0 : tensor<4x1x3x1xf32>
// CHECK-NEXT:    %1 = stablehlo.multiply %cst, %0 : tensor<4x1x3x1xf32>
// CHECK-NEXT:    return %1 : tensor<4x1x3x1xf32>
// CHECK-NEXT:  }

module {
  func.func @t3_bcast_reshape(%arg0: tensor<10x16xf32>, %arg1: tensor<1x5x2xf32>) -> tensor<10x16xf32> {
    %0 = stablehlo.sqrt %arg1 : tensor<1x5x2xf32>
    %1 = stablehlo.broadcast_in_dim %0, dims = [2, 1, 0] : (tensor<1x5x2xf32>) -> tensor<2x5x16xf32>
    %2 = stablehlo.reshape %1 : (tensor<2x5x16xf32>) -> tensor<10x16xf32>
    %3 = stablehlo.divide %arg0, %2 : tensor<10x16xf32>
    return %3 : tensor<10x16xf32>
  }
}

// CHECK-LABEL: func.func @t3_bcast_reshape
// CHECK-NOT: stablehlo.sqrt
// CHECK-NOT: stablehlo.divide
// CHECK: %[[R:.*]] = stablehlo.rsqrt %arg1 : tensor<1x5x2xf32>
// CHECK: %[[B:.*]] = stablehlo.broadcast_in_dim %[[R]]
// CHECK: %[[S:.*]] = stablehlo.reshape %[[B]]
// CHECK: %[[M:.*]] = stablehlo.multiply %arg0, %[[S]]
// CHECK: return %[[M]]
