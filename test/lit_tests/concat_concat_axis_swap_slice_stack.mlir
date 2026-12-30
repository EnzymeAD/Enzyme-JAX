// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=concat_concat_axis_swap;concat_slice_stack" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// A concatenate along dim 3 of concatenates along dim 2. Along dim 3 the
// operands are unit slices of %arg0 that move along its dim 3, each read
// through the same reshape and broadcast: a stack that concat_slice_stack
// turns into one slice, once the axes are swapped.
func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<30x5x2x4xf64> {
  %1 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %2 = stablehlo.reshape %1 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %3 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %4 = stablehlo.reshape %3 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %5 = stablehlo.broadcast_in_dim %2, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %6 = stablehlo.broadcast_in_dim %4, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %7 = stablehlo.concatenate %5, %6, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %8 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %9 = stablehlo.reshape %8 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %10 = stablehlo.broadcast_in_dim %9, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %11 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %12 = stablehlo.reshape %11 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %13 = stablehlo.broadcast_in_dim %12, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %14 = stablehlo.concatenate %10, %13, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %15 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %16 = stablehlo.reshape %15 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %17 = stablehlo.broadcast_in_dim %16, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %18 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %19 = stablehlo.reshape %18 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %20 = stablehlo.broadcast_in_dim %19, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %21 = stablehlo.concatenate %17, %20, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %22 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %23 = stablehlo.reshape %22 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %24 = stablehlo.broadcast_in_dim %23, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %25 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %26 = stablehlo.reshape %25 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %27 = stablehlo.broadcast_in_dim %26, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %28 = stablehlo.concatenate %24, %27, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %29 = stablehlo.concatenate %7, %14, %21, %28, dim = 3 : (tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>) -> tensor<30x5x2x4xf64>
  return %29 : tensor<30x5x2x4xf64>
}

// The same, but the slices along dim 3 are not consecutive (0, 2, 1, 3), so
// there is no stack to form and the axes are not swapped.
func.func @not_consecutive(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<30x5x2x4xf64> {
  %1 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %2 = stablehlo.reshape %1 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %3 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 0:1, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %4 = stablehlo.reshape %3 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %5 = stablehlo.broadcast_in_dim %2, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %6 = stablehlo.broadcast_in_dim %4, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %7 = stablehlo.concatenate %5, %6, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %8 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %9 = stablehlo.reshape %8 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %10 = stablehlo.broadcast_in_dim %9, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %11 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 2:3, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %12 = stablehlo.reshape %11 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %13 = stablehlo.broadcast_in_dim %12, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %14 = stablehlo.concatenate %10, %13, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %15 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %16 = stablehlo.reshape %15 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %17 = stablehlo.broadcast_in_dim %16, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %18 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 1:2, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %19 = stablehlo.reshape %18 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %20 = stablehlo.broadcast_in_dim %19, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %21 = stablehlo.concatenate %17, %20, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %22 = stablehlo.slice %arg0 [0:1, 0:1, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %23 = stablehlo.reshape %22 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %24 = stablehlo.broadcast_in_dim %23, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %25 = stablehlo.slice %arg0 [1:2, 1:2, 0:5, 3:4, 0:30] : (tensor<2x2x5x4x30xf64>) -> tensor<1x1x5x1x30xf64>
  %26 = stablehlo.reshape %25 : (tensor<1x1x5x1x30xf64>) -> tensor<5x30xf64>
  %27 = stablehlo.broadcast_in_dim %26, dims = [1, 0] : (tensor<5x30xf64>) -> tensor<30x5x1x1xf64>
  %28 = stablehlo.concatenate %24, %27, dim = 2 : (tensor<30x5x1x1xf64>, tensor<30x5x1x1xf64>) -> tensor<30x5x2x1xf64>
  %29 = stablehlo.concatenate %7, %14, %21, %28, dim = 3 : (tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>, tensor<30x5x2x1xf64>) -> tensor<30x5x2x4xf64>
  return %29 : tensor<30x5x2x4xf64>
}

// CHECK: func.func @main(%arg0: tensor<2x2x5x4x30xf64>) -> tensor<30x5x2x4xf64> {
// CHECK-NEXT: %0 = stablehlo.reshape %arg0 : (tensor<2x2x5x4x30xf64>) -> tensor<2x2x5x4x1x30xf64>
// CHECK-NEXT: %1 = stablehlo.slice %0 [0:1, 0:1, 0:5, 0:4, 0:1, 0:30] : (tensor<2x2x5x4x1x30xf64>) -> tensor<1x1x5x4x1x30xf64>
// CHECK-NEXT: %2 = stablehlo.transpose %1, dims = [3, 0, 1, 2, 4, 5] : (tensor<1x1x5x4x1x30xf64>) -> tensor<4x1x1x5x1x30xf64>
// CHECK-NEXT: %3 = stablehlo.reshape %2 : (tensor<4x1x1x5x1x30xf64>) -> tensor<4x5x30xf64>
// CHECK-NEXT: %4 = stablehlo.broadcast_in_dim %3, dims = [0, 2, 1] : (tensor<4x5x30xf64>) -> tensor<4x30x5x1x1xf64>
// CHECK-NEXT: %5 = stablehlo.reshape %4 : (tensor<4x30x5x1x1xf64>) -> tensor<4x30x5x1xf64>
// CHECK-NEXT: %6 = stablehlo.transpose %5, dims = [1, 2, 3, 0] : (tensor<4x30x5x1xf64>) -> tensor<30x5x1x4xf64>
// CHECK-NEXT: %7 = stablehlo.reshape %arg0 : (tensor<2x2x5x4x30xf64>) -> tensor<2x2x5x4x1x30xf64>
// CHECK-NEXT: %8 = stablehlo.slice %7 [1:2, 1:2, 0:5, 0:4, 0:1, 0:30] : (tensor<2x2x5x4x1x30xf64>) -> tensor<1x1x5x4x1x30xf64>
// CHECK-NEXT: %9 = stablehlo.transpose %8, dims = [3, 0, 1, 2, 4, 5] : (tensor<1x1x5x4x1x30xf64>) -> tensor<4x1x1x5x1x30xf64>
// CHECK-NEXT: %10 = stablehlo.reshape %9 : (tensor<4x1x1x5x1x30xf64>) -> tensor<4x5x30xf64>
// CHECK-NEXT: %11 = stablehlo.broadcast_in_dim %10, dims = [0, 2, 1] : (tensor<4x5x30xf64>) -> tensor<4x30x5x1x1xf64>
// CHECK-NEXT: %12 = stablehlo.reshape %11 : (tensor<4x30x5x1x1xf64>) -> tensor<4x30x5x1xf64>
// CHECK-NEXT: %13 = stablehlo.transpose %12, dims = [1, 2, 3, 0] : (tensor<4x30x5x1xf64>) -> tensor<30x5x1x4xf64>
// CHECK-NEXT: %14 = stablehlo.concatenate %6, %13, dim = 2 : (tensor<30x5x1x4xf64>, tensor<30x5x1x4xf64>) -> tensor<30x5x2x4xf64>
// CHECK-NEXT: return %14 : tensor<30x5x2x4xf64>
// CHECK-NEXT: }

// CHECK: func.func @not_consecutive
// CHECK: %[[R:.+]] = stablehlo.concatenate %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, dim = 3
// CHECK-NEXT: return %[[R]]
