// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dynamic_slice_dynamic_slice<1>;slice_dynamic_slice<1>;dynamic_slice_slice<1>;dynamic_slice_reshape_dynamic_slice<1>;slice_reshape_dynamic_slice<1>;dynamic_slice_reshape_slice<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// A start that is out of range clamps in each slice on its own. Adding the
// starts first clamps the sum instead.

// CHECK-LABEL: func.func @ds_ds
// CHECK-DAG: %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[TWO:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK: %[[S:.+]] = stablehlo.clamp %[[ZERO]], %c, %[[TWO]]
// CHECK: stablehlo.add %[[ZERO]], %[[S]]
func.func @ds_ds(%x: tensor<4xf32>) -> tensor<1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c10, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %a, %c0, sizes = [1] : (tensor<2xf32>, tensor<i32>) -> tensor<1xf32>
  return %b : tensor<1xf32>
}

// -----

// CHECK-LABEL: func.func @slice_ds
// CHECK: stablehlo.clamp
// CHECK: stablehlo.dynamic_slice
func.func @slice_ds(%x: tensor<4xf32>) -> tensor<1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c10, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.slice %a [0:1] : (tensor<2xf32>) -> tensor<1xf32>
  return %b : tensor<1xf32>
}

// -----

// The outer start clamps to the slice's extent, not the operand's.
// CHECK-LABEL: func.func @ds_slice
// CHECK: %[[ONE:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK: stablehlo.clamp %{{.+}}, %c, %[[ONE]]
func.func @ds_slice(%x: tensor<4xf32>) -> tensor<1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %a = stablehlo.slice %x [0:2] : (tensor<4xf32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %a, %c10, sizes = [1] : (tensor<2xf32>, tensor<i32>) -> tensor<1xf32>
  return %b : tensor<1xf32>
}

// -----

// CHECK-LABEL: func.func @ds_reshape_ds
// CHECK: stablehlo.clamp
// CHECK: stablehlo.dynamic_slice
func.func @ds_reshape_ds(%x: tensor<4xf32>) -> tensor<1x1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c10, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %r = stablehlo.reshape %a : (tensor<2xf32>) -> tensor<1x2xf32>
  %b = stablehlo.dynamic_slice %r, %c0, %c0, sizes = [1, 1] : (tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x1xf32>
  return %b : tensor<1x1xf32>
}

// -----

// A negative start clamps to zero.
// CHECK-LABEL: func.func @ds_ds_negative
// CHECK: stablehlo.clamp
func.func @ds_ds_negative(%x: tensor<4xf32>) -> tensor<1xf32> {
  %cm = stablehlo.constant dense<-5> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %cm, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %b = stablehlo.dynamic_slice %a, %c1, sizes = [1] : (tensor<2xf32>, tensor<i32>) -> tensor<1xf32>
  return %b : tensor<1xf32>
}

// -----

// Starts that are in range are added without being clamped.
// CHECK-LABEL: func.func @ds_ds_in_range
// CHECK-NOT: stablehlo.clamp
// CHECK: %[[SUM:.+]] = stablehlo.add
// CHECK: stablehlo.dynamic_slice %arg0, %[[SUM]], sizes = [1]
func.func @ds_ds_in_range(%x: tensor<6xf32>) -> tensor<1xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c1, sizes = [4] : (tensor<6xf32>, tensor<i32>) -> tensor<4xf32>
  %b = stablehlo.dynamic_slice %a, %c2, sizes = [1] : (tensor<4xf32>, tensor<i32>) -> tensor<1xf32>
  return %b : tensor<1xf32>
}

// -----

// Runtime starts are clamped in each slice before they are added.
// CHECK-LABEL: func.func @ds_ds_runtime
// CHECK: stablehlo.clamp %{{.+}}, %arg1, %{{.+}}
// CHECK: stablehlo.clamp %{{.+}}, %arg2, %{{.+}}
// CHECK: stablehlo.add
// CHECK: stablehlo.dynamic_slice %arg0
func.func @ds_ds_runtime(%x: tensor<8xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<2xf32> {
  %a = stablehlo.dynamic_slice %x, %i, sizes = [5] : (tensor<8xf32>, tensor<i32>) -> tensor<5xf32>
  %b = stablehlo.dynamic_slice %a, %j, sizes = [2] : (tensor<5xf32>, tensor<i32>) -> tensor<2xf32>
  return %b : tensor<2xf32>
}

// -----

// Only the dimension that can go out of range is clamped.
// CHECK-LABEL: func.func @ds_ds_two_dims
// CHECK: %[[LIM:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK: stablehlo.clamp %{{.+}}, %arg1, %[[LIM]]
// CHECK: stablehlo.dynamic_slice %arg0, %{{.+}}, %{{.+}}, sizes = [3, 1]
func.func @ds_ds_two_dims(%x: tensor<3x4xf32>, %i: tensor<i32>) -> tensor<3x1xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c0, %i, sizes = [3, 2] : (tensor<3x4xf32>, tensor<i32>, tensor<i32>) -> tensor<3x2xf32>
  %b = stablehlo.dynamic_slice %a, %c0, %c0, sizes = [3, 1] : (tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<3x1xf32>
  return %b : tensor<3x1xf32>
}

// -----

// A slice of a dynamic slice whose start is out of range reads the clamped
// window.
// CHECK-LABEL: func.func @slice_ds_runtime
// CHECK: stablehlo.clamp
// CHECK: stablehlo.add
// CHECK: stablehlo.dynamic_slice %arg0
func.func @slice_ds_runtime(%x: tensor<8xf32>, %i: tensor<i32>) -> tensor<2xf32> {
  %a = stablehlo.dynamic_slice %x, %i, sizes = [5] : (tensor<8xf32>, tensor<i32>) -> tensor<5xf32>
  %b = stablehlo.slice %a [1:3] : (tensor<5xf32>) -> tensor<2xf32>
  return %b : tensor<2xf32>
}

// -----

// CHECK-LABEL: func.func @slice_reshape_ds
// CHECK: stablehlo.clamp
func.func @slice_reshape_ds(%x: tensor<4xf32>) -> tensor<1x1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %a = stablehlo.dynamic_slice %x, %c10, sizes = [2] : (tensor<4xf32>, tensor<i32>) -> tensor<2xf32>
  %r = stablehlo.reshape %a : (tensor<2xf32>) -> tensor<1x2xf32>
  %b = stablehlo.slice %r [0:1, 0:1] : (tensor<1x2xf32>) -> tensor<1x1xf32>
  return %b : tensor<1x1xf32>
}

// -----

// CHECK-LABEL: func.func @ds_reshape_slice
// CHECK: stablehlo.clamp
func.func @ds_reshape_slice(%x: tensor<4xf32>) -> tensor<1x1xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %a = stablehlo.slice %x [0:2] : (tensor<4xf32>) -> tensor<2xf32>
  %r = stablehlo.reshape %a : (tensor<2xf32>) -> tensor<1x2xf32>
  %b = stablehlo.dynamic_slice %r, %c0, %c10, sizes = [1, 1] : (tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x1xf32>
  return %b : tensor<1x1xf32>
}
