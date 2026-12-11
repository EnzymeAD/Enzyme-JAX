// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s

// A concatenate along dim 3 of concatenates along dim 2, whose operands are
// reshaped unit slices that are adjacent along dim 3 of %arg0. Swapping the
// axes lets each row merge into one slice of the whole of that dimension.
func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<5x30x2x4xf64> {
  %1 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %2 = stablehlo.reshape %1 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %3 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %4 = stablehlo.reshape %3 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %5 = stablehlo.concatenate %2, %4, dim = 2 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x2x1xf64>
  %6 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %7 = stablehlo.reshape %6 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %8 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %9 = stablehlo.reshape %8 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %10 = stablehlo.concatenate %7, %9, dim = 2 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x2x1xf64>
  %11 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %12 = stablehlo.reshape %11 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %13 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %14 = stablehlo.reshape %13 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %15 = stablehlo.concatenate %12, %14, dim = 2 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x2x1xf64>
  %16 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %17 = stablehlo.reshape %16 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %18 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %19 = stablehlo.reshape %18 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %20 = stablehlo.concatenate %17, %19, dim = 2 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x2x1xf64>
  %21 = stablehlo.concatenate %5, %10, %15, %20, dim = 3 : (tensor<5x30x2x1xf64>, tensor<5x30x2x1xf64>, tensor<5x30x2x1xf64>, tensor<5x30x2x1xf64>) -> tensor<5x30x2x4xf64>
  return %21 : tensor<5x30x2x4xf64>
}

// CHECK: func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<5x30x2x4xf64> {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x4x30xf64>
// CHECK-NEXT:    %1 = stablehlo.transpose %0, dims = [0, 1, 2, 4, 3] : (tensor<1x1x5x4x30xf64>) -> tensor<1x1x5x30x4xf64>
// CHECK-NEXT:    %2 = stablehlo.reshape %1 : (tensor<1x1x5x30x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    %3 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 0:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x4x30xf64>
// CHECK-NEXT:    %4 = stablehlo.transpose %3, dims = [0, 1, 2, 4, 3] : (tensor<1x1x5x4x30xf64>) -> tensor<1x1x5x30x4xf64>
// CHECK-NEXT:    %5 = stablehlo.reshape %4 : (tensor<1x1x5x30x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    %6 = stablehlo.concatenate %2, %5, dim = 2 : (tensor<5x30x1x4xf64>, tensor<5x30x1x4xf64>) -> tensor<5x30x2x4xf64>
// CHECK-NEXT:    return %6 : tensor<5x30x2x4xf64>
// CHECK-NEXT:  }
