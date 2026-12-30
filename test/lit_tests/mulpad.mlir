// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{no_nan=true})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s --check-prefix=IEEE

// IEEE-LABEL: @pad_multiply
// IEEE: stablehlo.pad
// IEEE: stablehlo.multiply %{{.*}}, %{{.*}} : tensor<1x3x2048xf32>
// CHECK-LABEL: @pad_multiply
// CHECK:  %[[SLICE:.+]] = stablehlo.slice %{{.*}} [0:1, 0:3, 1024:2048]
// CHECK:  %[[MUL:.+]] = stablehlo.multiply %[[SLICE]], %{{.*}} : tensor<1x3x1024xf32>
// CHECK:  stablehlo.pad %[[MUL]], %{{.*}}, low = [0, 0, 1024], high = [0, 0, 0], interior = [0, 0, 0]
func.func @pad_multiply(%4: tensor<1x3x1024xf32>, %2: tensor<1x3x2048xf32>) -> tensor<1x3x2048xf32> {
  %constant_0 = stablehlo.constant dense<0.0> : tensor<f32>
  %5 = stablehlo.pad %4, %constant_0, low = [0, 0, 1024], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x3x1024xf32>, tensor<f32>) -> tensor<1x3x2048xf32>
  %7 = stablehlo.multiply %5, %2 : tensor<1x3x2048xf32>
  return %7 : tensor<1x3x2048xf32>
}

func.func @pad_multiply_inv(%4: tensor<1x3x2048xf32>, %2: tensor<1x3x1024xf32>) -> tensor<1x3x1024xf32> {
  %constant_0 = stablehlo.constant dense<0.0> : tensor<f32>
  %5 = stablehlo.pad %4, %constant_0, low = [0, 0, -1024], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x3x2048xf32>, tensor<f32>) -> tensor<1x3x1024xf32>
  %7 = stablehlo.multiply %5, %2 : tensor<1x3x1024xf32>
  return %7 : tensor<1x3x1024xf32>
}

// CHECK:  func.func @pad_multiply_inv(%arg0: tensor<1x3x2048xf32>, %arg1: tensor<1x3x1024xf32>) 
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:1, 0:3, 1024:2048] : (tensor<1x3x2048xf32>) -> tensor<1x3x1024xf32>
// CHECK-NEXT:    %1 = stablehlo.multiply %0, %arg1 : tensor<1x3x1024xf32>
// CHECK-NEXT:    return %1 : tensor<1x3x1024xf32>
// CHECK-NEXT:  }

// Without no_nan, 0 * y is NaN for y infinite or NaN, so the pad must stay.
// IEEE-LABEL: func.func @pad_multiply_2d
// IEEE: stablehlo.pad
// IEEE: stablehlo.multiply
// CHECK-LABEL: func.func @pad_multiply_2d
// CHECK: stablehlo.slice
// CHECK: stablehlo.multiply
// CHECK: stablehlo.pad
func.func @pad_multiply_2d(%4: tensor<4x4xf32>, %2: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %c = stablehlo.constant dense<0.0> : tensor<f32>
  %5 = stablehlo.pad %4, %c, low = [2, 2], high = [2, 2], interior = [0, 0] : (tensor<4x4xf32>, tensor<f32>) -> tensor<8x8xf32>
  %7 = stablehlo.multiply %5, %2 : tensor<8x8xf32>
  return %7 : tensor<8x8xf32>
}
