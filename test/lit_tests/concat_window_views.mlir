// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=concat_reshape_slice" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// The operands of each concatenate are adjacent windows of %arg0 along its
// dimension 3, built in different ways: a reshape of a slice, a reshape of a
// slice of a transpose, and a transpose of a reshape of a slice of a
// broadcast that only permutes dimensions and inserts a unit one.
func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> (tensor<5x30x1x4xf64>, tensor<5x30x1x4xf64>) {
  %1 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %2 = stablehlo.reshape %1 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %3 = stablehlo.broadcast_in_dim %arg0, dims = [1, 2, 3, 0, 5] : (tensor<2x2x5x4x30xf64>) -> tensor<4x2x2x5x1x30xf64>
  %4 = stablehlo.slice %3 [0:2, 1:2, 1:2, 0:5, 0:1, 0:30] : (tensor<4x2x2x5x1x30xf64>) -> tensor<2x1x1x5x1x30xf64>
  %5 = stablehlo.reshape %4 : (tensor<2x1x1x5x1x30xf64>) -> tensor<2x5x30x1xf64>
  %6 = stablehlo.transpose %5, dims = [1, 2, 3, 0] : (tensor<2x5x30x1xf64>) -> tensor<5x30x1x2xf64>
  %7 = stablehlo.transpose %arg0, dims = [0, 1, 2, 4, 3] : (tensor<2x2x5x4x30xf64>) -> tensor<2x2x5x30x4xf64>
  %8 = stablehlo.slice %7 [0:1, 0:1, 0:5, 0:30, 1:3] : (tensor<2x2x5x30x4xf64>) -> tensor<1x1x5x30x2xf64>
  %9 = stablehlo.reshape %8 : (tensor<1x1x5x30x2xf64>) -> tensor<5x30x1x2xf64>
  %10 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %11 = stablehlo.reshape %10 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %12 = stablehlo.concatenate %2, %9, %11, dim = 3 : (tensor<5x30x1x1xf64>, tensor<5x30x1x2xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x1x4xf64>
  %13 = stablehlo.slice %7 [1:2, 1:2, 0:5, 0:30, 2:4] : (tensor<2x2x5x30x4xf64>) -> tensor<1x1x5x30x2xf64>
  %14 = stablehlo.reshape %13 : (tensor<1x1x5x30x2xf64>) -> tensor<5x30x1x2xf64>
  %15 = stablehlo.concatenate %6, %14, dim = 3 : (tensor<5x30x1x2xf64>, tensor<5x30x1x2xf64>) -> tensor<5x30x1x4xf64>
  return %12, %15 : tensor<5x30x1x4xf64>, tensor<5x30x1x4xf64>
}

// Windows of %arg0 that are not adjacent along the dimension concatenated
// along (here in the wrong order) are left alone.
func.func @not_adjacent(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<5x30x1x2xf64> {
  %0 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %1 = stablehlo.reshape %0 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30x1x1xf64>
  %2 = stablehlo.transpose %arg0, dims = [0, 1, 2, 4, 3] : (tensor<2x2x5x4x30xf64>) -> tensor<2x2x5x30x4xf64>
  %3 = stablehlo.slice %2 [0:1, 0:1, 0:5, 0:30, 0:1] : (tensor<2x2x5x30x4xf64>) -> tensor<1x1x5x30x1xf64>
  %4 = stablehlo.reshape %3 : (tensor<1x1x5x30x1xf64>) -> tensor<5x30x1x1xf64>
  %5 = stablehlo.concatenate %1, %4, dim = 3 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x1x2xf64>
  return %5 : tensor<5x30x1x2xf64>
}

// CHECK: func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> (tensor<5x30x1x4xf64>, tensor<5x30x1x4xf64>) {
// CHECK-NEXT:    %0 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x4x30xf64>
// CHECK-NEXT:    %1 = stablehlo.transpose %0, dims = [0, 1, 2, 4, 3] : (tensor<1x1x5x4x30xf64>) -> tensor<1x1x5x30x4xf64>
// CHECK-NEXT:    %2 = stablehlo.reshape %1 : (tensor<1x1x5x30x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    %3 = stablehlo.concatenate %2, dim = 3 : (tensor<5x30x1x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    %4 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 0:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x4x30xf64>
// CHECK-NEXT:    %5 = stablehlo.transpose %4, dims = [0, 1, 2, 4, 3] : (tensor<1x1x5x4x30xf64>) -> tensor<1x1x5x30x4xf64>
// CHECK-NEXT:    %6 = stablehlo.reshape %5 : (tensor<1x1x5x30x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    %7 = stablehlo.concatenate %6, dim = 3 : (tensor<5x30x1x4xf64>) -> tensor<5x30x1x4xf64>
// CHECK-NEXT:    return %3, %7 : tensor<5x30x1x4xf64>, tensor<5x30x1x4xf64>
// CHECK-NEXT:  }

// CHECK: func.func @not_adjacent(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<5x30x1x2xf64> {
// CHECK:    %5 = stablehlo.concatenate %1, %4, dim = 3 : (tensor<5x30x1x1xf64>, tensor<5x30x1x1xf64>) -> tensor<5x30x1x2xf64>
// CHECK-NEXT:    return %5 : tensor<5x30x1x2xf64>
