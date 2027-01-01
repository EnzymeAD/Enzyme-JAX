// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=slice_of_dynamic_update" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// One element written at index 7 of six does not fit there: the start index is
// clamped to 5, and that is the element the slice reads.
func.func @past_the_end(%x: tensor<6xf32>, %u: tensor<1xf32>) -> tensor<1xf32> {
  %c = stablehlo.constant dense<7> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<6xf32>, tensor<1xf32>, tensor<i64>) -> tensor<6xf32>
  %s = stablehlo.slice %d [5:6] : (tensor<6xf32>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// CHECK-LABEL: func.func @past_the_end
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg1 [0:1] : (tensor<1xf32>) -> tensor<1xf32>
// CHECK-NEXT: return %[[S]]

// -----

// Three elements from index 5 on are written at 3 to 5: index 5 holds the last
// of them, not the first.
func.func @partly_past_the_end(%x: tensor<6xf32>, %u: tensor<3xf32>) -> tensor<1xf32> {
  %c = stablehlo.constant dense<5> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<6xf32>, tensor<3xf32>, tensor<i64>) -> tensor<6xf32>
  %s = stablehlo.slice %d [5:6] : (tensor<6xf32>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// CHECK-LABEL: func.func @partly_past_the_end
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg1 [2:3] : (tensor<3xf32>) -> tensor<1xf32>
// CHECK-NEXT: return %[[S]]

// -----

// A negative start index is clamped to 0.
func.func @negative(%x: tensor<6xf32>, %u: tensor<2xf32>) -> tensor<1xf32> {
  %c = stablehlo.constant dense<-3> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<6xf32>, tensor<2xf32>, tensor<i64>) -> tensor<6xf32>
  %s = stablehlo.slice %d [1:2] : (tensor<6xf32>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// CHECK-LABEL: func.func @negative
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg1 [1:2] : (tensor<2xf32>) -> tensor<1xf32>
// CHECK-NEXT: return %[[S]]

// -----

// What the clamped update does not write is still read from the operand.
func.func @before_the_clamped_update(%x: tensor<6xf32>, %u: tensor<1xf32>) -> tensor<2xf32> {
  %c = stablehlo.constant dense<7> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<6xf32>, tensor<1xf32>, tensor<i64>) -> tensor<6xf32>
  %s = stablehlo.slice %d [3:5] : (tensor<6xf32>) -> tensor<2xf32>
  return %s : tensor<2xf32>
}

// CHECK-LABEL: func.func @before_the_clamped_update
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg0 [3:5] : (tensor<6xf32>) -> tensor<2xf32>
// CHECK-NEXT: return %[[S]]

// -----

// The slice reads elements 4 and 5, of which the clamped update only writes
// the second: it stays a slice of the updated tensor.
func.func @across_the_clamped_update(%x: tensor<6xf32>, %u: tensor<1xf32>) -> tensor<2xf32> {
  %c = stablehlo.constant dense<7> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c : (tensor<6xf32>, tensor<1xf32>, tensor<i64>) -> tensor<6xf32>
  %s = stablehlo.slice %d [4:6] : (tensor<6xf32>) -> tensor<2xf32>
  return %s : tensor<2xf32>
}

// CHECK-LABEL: func.func @across_the_clamped_update
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %arg1, %{{.+}} : (tensor<6xf32>, tensor<1xf32>, tensor<i64>) -> tensor<6xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[D]] [4:6] : (tensor<6xf32>) -> tensor<2xf32>
// CHECK-NEXT: return %[[S]]

// -----

// Two dimensions, the second clamped from 9 to 4, under a transpose.
func.func @transposed(%x: tensor<4x6xf32>, %u: tensor<2x2xf32>) -> tensor<2x2xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c9 = stablehlo.constant dense<9> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c1, %c9 : (tensor<4x6xf32>, tensor<2x2xf32>, tensor<i64>, tensor<i64>) -> tensor<4x6xf32>
  %t = stablehlo.transpose %d, dims = [1, 0] : (tensor<4x6xf32>) -> tensor<6x4xf32>
  %s = stablehlo.slice %t [4:6, 1:3] : (tensor<6x4xf32>) -> tensor<2x2xf32>
  return %s : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @transposed
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %arg1 [0:2, 0:2] : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: %[[T:.+]] = stablehlo.transpose %[[S]], dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
// CHECK-NEXT: return %[[T]]
