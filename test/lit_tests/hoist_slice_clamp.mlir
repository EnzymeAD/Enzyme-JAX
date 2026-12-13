// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=hoist_slice<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// The update at start 10 clamps to 2, so it overwrites the window the slice
// reads and the slice cannot be hoisted out of the loop.
// CHECK-LABEL: func.func @main
// CHECK: stablehlo.while
// CHECK: stablehlo.slice %iterArg_{{[0-9]+}} [2:4]
func.func @main(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c10 = stablehlo.constant dense<10> : tensor<i64>
  %z = stablehlo.constant dense<0.0> : tensor<2xf32>
  %r:3 = stablehlo.while(%i = %c0, %t = %x, %acc = %z) : tensor<i64>, tensor<4xf32>, tensor<2xf32>
   cond {
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %s = stablehlo.slice %t [2:4] : (tensor<4xf32>) -> tensor<2xf32>
    %t2 = stablehlo.dynamic_update_slice %t, %u, %c10 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
    %i2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %i2, %t2, %s : tensor<i64>, tensor<4xf32>, tensor<2xf32>
  }
  return %r#2 : tensor<2xf32>
}

// -----

// A negative start clamps to 0, onto the window the slice reads.
// CHECK-LABEL: func.func @negative_start_overlaps
// CHECK: stablehlo.while
// CHECK: stablehlo.slice %iterArg_{{[0-9]+}} [0:2]
func.func @negative_start_overlaps(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %cu = stablehlo.constant dense<-3> : tensor<i64>
  %z = stablehlo.constant dense<0.0> : tensor<2xf32>
  %r:3 = stablehlo.while(%i = %c0, %t = %x, %acc = %z) : tensor<i64>, tensor<4xf32>, tensor<2xf32>
   cond {
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %s = stablehlo.slice %t [0:2] : (tensor<4xf32>) -> tensor<2xf32>
    %t2 = stablehlo.dynamic_update_slice %t, %u, %cu : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
    %i2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %i2, %t2, %s : tensor<i64>, tensor<4xf32>, tensor<2xf32>
  }
  return %r#2 : tensor<2xf32>
}

// -----

// The start 10 clamps to 4, away from the window the slice reads, so the
// slice reads the loop invariant operand.
// CHECK-LABEL: func.func @clamped_start_disjoint
// CHECK: stablehlo.while
// CHECK: stablehlo.slice %arg0 [0:2]
func.func @clamped_start_disjoint(%x: tensor<6xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %cu = stablehlo.constant dense<10> : tensor<i64>
  %z = stablehlo.constant dense<0.0> : tensor<2xf32>
  %r:3 = stablehlo.while(%i = %c0, %t = %x, %acc = %z) : tensor<i64>, tensor<6xf32>, tensor<2xf32>
   cond {
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %s = stablehlo.slice %t [0:2] : (tensor<6xf32>) -> tensor<2xf32>
    %t2 = stablehlo.dynamic_update_slice %t, %u, %cu : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
    %i2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %i2, %t2, %s : tensor<i64>, tensor<6xf32>, tensor<2xf32>
  }
  return %r#2 : tensor<2xf32>
}

// -----

// An update in range and disjoint from the slice reads the loop invariant operand.
// CHECK-LABEL: func.func @in_range_disjoint
// CHECK: stablehlo.while
// CHECK: stablehlo.slice %arg0 [3:5]
func.func @in_range_disjoint(%x: tensor<6xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %cu = stablehlo.constant dense<0> : tensor<i64>
  %z = stablehlo.constant dense<0.0> : tensor<2xf32>
  %r:3 = stablehlo.while(%i = %c0, %t = %x, %acc = %z) : tensor<i64>, tensor<6xf32>, tensor<2xf32>
   cond {
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %s = stablehlo.slice %t [3:5] : (tensor<6xf32>) -> tensor<2xf32>
    %t2 = stablehlo.dynamic_update_slice %t, %u, %cu : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
    %i2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %i2, %t2, %s : tensor<i64>, tensor<6xf32>, tensor<2xf32>
  }
  return %r#2 : tensor<2xf32>
}

// -----

// An update in range that overlaps the slice does.
// CHECK-LABEL: func.func @in_range_overlap
// CHECK: stablehlo.while
// CHECK: stablehlo.slice %iterArg_{{[0-9]+}} [2:4]
func.func @in_range_overlap(%x: tensor<6xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %cu = stablehlo.constant dense<3> : tensor<i64>
  %z = stablehlo.constant dense<0.0> : tensor<2xf32>
  %r:3 = stablehlo.while(%i = %c0, %t = %x, %acc = %z) : tensor<i64>, tensor<6xf32>, tensor<2xf32>
   cond {
    %p = stablehlo.compare LT, %i, %c3 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %s = stablehlo.slice %t [2:4] : (tensor<6xf32>) -> tensor<2xf32>
    %t2 = stablehlo.dynamic_update_slice %t, %u, %cu : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
    %i2 = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %i2, %t2, %s : tensor<i64>, tensor<6xf32>, tensor<2xf32>
  }
  return %r#2 : tensor<2xf32>
}
