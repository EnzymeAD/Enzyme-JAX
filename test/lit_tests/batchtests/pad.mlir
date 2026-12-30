// RUN: enzymexlamlir-opt %s --enzyme-batch --enzyme-hlo-opt | FileCheck %s

module {
  func.func private @pad(%arg0: tensor<16xf64>) -> (tensor<19xf64>) {
    %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
    %0 = stablehlo.pad %arg0, %cst, low = [2], high = [1], interior = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<19xf64>
    return %0 : tensor<19xf64>
  }
  func.func @main(%arg0: tensor<4x16xf64>) -> (tensor<4x19xf64>) {
    %1 = enzyme.batch @pad(%arg0) <{batch_shape = array<i64: 4>}> : (tensor<4x16xf64>) -> (tensor<4x19xf64>)
    return %1 : tensor<4x19xf64>
  }
}

// CHECK: func.func private @batched_pad(%arg0: tensor<4x16xf64>) -> tensor<4x19xf64> {
// CHECK-NEXT:     %cst = stablehlo.constant dense<0.000000e+00> : tensor<f64>
// CHECK-NEXT:     %0 = stablehlo.pad %arg0, %cst, low = [0, 2], high = [0, 1], interior = [0, 0] : (tensor<4x16xf64>, tensor<f64>) -> tensor<4x19xf64>
// CHECK-NEXT:     return %0 : tensor<4x19xf64>
// CHECK-NEXT: }

module {
  func.func private @pad2(%arg0: tensor<16xf64>, %cst: tensor<f64>) -> (tensor<19xf64>) {
    %0 = stablehlo.pad %arg0, %cst, low = [2], high = [1], interior = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<19xf64>
    return %0 : tensor<19xf64>
  }
  func.func @main(%arg0: tensor<4x16xf64>, %arg1: tensor<4xf64>) -> (tensor<4x19xf64>) {
    %1 = enzyme.batch @pad2(%arg0, %arg1) <{batch_shape = array<i64: 4>}> : (tensor<4x16xf64>, tensor<4xf64>) -> (tensor<4x19xf64>)
    return %1 : tensor<4x19xf64>
  }
}

// CHECK: func.func private @batched_pad2(%arg0: tensor<4x16xf64>, %arg1: tensor<4xf64>) -> tensor<4x19xf64> {
// CHECK-NEXT:     %0 = stablehlo.broadcast_in_dim %arg1, dims = [0] : (tensor<4xf64>) -> tensor<4x2xf64>
// CHECK-NEXT:     %1 = stablehlo.reshape %arg1 : (tensor<4xf64>) -> tensor<4x1xf64>
// CHECK-NEXT:     %2 = stablehlo.concatenate %0, %arg0, %1, dim = 1 : (tensor<4x2xf64>, tensor<4x16xf64>, tensor<4x1xf64>) -> tensor<4x19xf64>
// CHECK-NEXT:     return %2 : tensor<4x19xf64>
// CHECK-NEXT: }
