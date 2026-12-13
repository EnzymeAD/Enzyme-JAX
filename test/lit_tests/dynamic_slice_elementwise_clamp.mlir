// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dynamic_slice_elementwise<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The start 4 clamps to 3, so the two slices overlap and merging them as
// [3, 5) would not clamp the same way.
// CHECK-LABEL: func.func @constant_out_of_range
// CHECK: stablehlo.negate %arg0 : tensor<4xf32>
// CHECK-COUNT-2: stablehlo.dynamic_slice
func.func @constant_out_of_range(%x: tensor<4xf32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c4, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  %b = stablehlo.dynamic_slice %e, %c3, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<1xf32>, tensor<1xf32>
}

// -----

// A runtime start clamps against the slice size, so slices of different
// sizes at the same start read different windows.
// CHECK-LABEL: func.func @runtime_sizes_differ
// CHECK: stablehlo.negate %arg0 : tensor<4xf32>
// CHECK-COUNT-2: stablehlo.dynamic_slice %{{.+}}, %arg1
func.func @runtime_sizes_differ(%x: tensor<4xf32>, %s: tensor<i32>) -> (tensor<2xf32>, tensor<4xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %a = stablehlo.dynamic_slice %e, %s, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %e, %s, sizes = [4] : (tensor<4xf32>, tensor<i32>) -> tensor<4xf32>
  return %a, %b : tensor<2xf32>, tensor<4xf32>
}

// -----

// A negative constant start is not the "not constant" marker.
// CHECK-LABEL: func.func @negative_constant
// CHECK: stablehlo.negate %arg0 : tensor<4xf32>
// CHECK-COUNT-2: stablehlo.dynamic_slice
func.func @negative_constant(%x: tensor<4xf32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %cm2 = stablehlo.constant dense<-2> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %cm2, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  %b = stablehlo.dynamic_slice %e, %c0, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<1xf32>, tensor<1xf32>
}

// -----

// Slices that stay in range are still merged.
// CHECK-LABEL: func.func @in_range
// CHECK: stablehlo.slice %arg0 [1:3]
// CHECK-NOT: stablehlo.dynamic_slice
func.func @in_range(%x: tensor<4xf32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c1, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  %b = stablehlo.dynamic_slice %e, %c2, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<1xf32>, tensor<1xf32>
}

// -----

// The same runtime start with the same size clamps alike in both slices.
// CHECK-LABEL: func.func @runtime_same_size
// CHECK: stablehlo.dynamic_slice %arg0, %arg1, sizes = [2]
// CHECK: stablehlo.negate
func.func @runtime_same_size(%x: tensor<4xf32>, %s: tensor<i32>) -> (tensor<2xf32>, tensor<2xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %a = stablehlo.dynamic_slice %e, %s, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %e, %s, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  return %a, %b : tensor<2xf32>, tensor<2xf32>
}

// -----

// A slice that ends at the end of the operand is in range.
// CHECK-LABEL: func.func @last_in_range
// CHECK: stablehlo.slice %arg0 [2:4]
// CHECK-NOT: stablehlo.dynamic_slice
func.func @last_in_range(%x: tensor<4xf32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c2, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  %b = stablehlo.dynamic_slice %e, %c3, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<1xf32>, tensor<1xf32>
}

// -----

// A slice that starts in range but whose size runs past the end clamps.
// CHECK-LABEL: func.func @size_past_end
// CHECK-COUNT-2: stablehlo.dynamic_slice
func.func @size_past_end(%x: tensor<4xf32>) -> (tensor<2xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c3, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %e, %c1, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<2xf32>, tensor<1xf32>
}

// -----

// A constant start and a runtime start on the same dimension are not merged.
// CHECK-LABEL: func.func @constant_and_runtime
// CHECK-COUNT-2: stablehlo.dynamic_slice
func.func @constant_and_runtime(%x: tensor<4xf32>, %s: tensor<i32>) -> (tensor<1xf32>, tensor<1xf32>) {
  %e = stablehlo.negate %x : tensor<4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c1, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  %b = stablehlo.dynamic_slice %e, %s, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %a, %b : tensor<1xf32>, tensor<1xf32>
}

// -----

// Only the second dimension is out of range.
// CHECK-LABEL: func.func @second_dim_out_of_range
// CHECK-COUNT-2: stablehlo.dynamic_slice
func.func @second_dim_out_of_range(%x: tensor<2x4xf32>) -> (tensor<2x1xf32>, tensor<2x1xf32>) {
  %e = stablehlo.negate %x : tensor<2x4xf32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c0, %c4, sizes = [2, 1] : (tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x1xf32>
  %b = stablehlo.dynamic_slice %e, %c0, %c2, sizes = [2, 1] : (tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x1xf32>
  return %a, %b : tensor<2x1xf32>, tensor<2x1xf32>
}

// -----

// In range on both dimensions, and merged along the second only.
// CHECK-LABEL: func.func @two_dims_in_range
// CHECK: stablehlo.slice %arg0 [0:2, 1:3]
// CHECK-NOT: stablehlo.dynamic_slice
func.func @two_dims_in_range(%x: tensor<2x4xf32>) -> (tensor<2x1xf32>, tensor<2x1xf32>) {
  %e = stablehlo.negate %x : tensor<2x4xf32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.dynamic_slice %e, %c0, %c1, sizes = [2, 1] : (tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x1xf32>
  %b = stablehlo.dynamic_slice %e, %c0, %c2, sizes = [2, 1] : (tensor<2x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x1xf32>
  return %a, %b : tensor<2x1xf32>, tensor<2x1xf32>
}
