// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-import-operators %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --enzyme-hlo-generate-td="patterns=recognize_rotate" --transform-interpreter --enzyme-hlo-remove-transform --distributed-import-operators %s | FileCheck %s --check-prefix=RECOGNIZED

// distributed-import-operators reads enzymexla.rotate as a rotate term in
// place: the rotated dimension keeps its place among the batch dimensions,
// named by the `dimension` param, so no transposes surround the term. The
// slices and concatenate that spell a rotation are raised to enzymexla.rotate
// by recognize_rotate, run before the import (RECOGNIZED).

// A rotation along dimension 0.
// CHECK-LABEL: func.func @rotate_leading_dimension
// CHECK-SAME: (%[[X:.*]]: tensor<16x8xf32>)
// CHECK-NOT: enzymexla.rotate
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) roles <([i, j])->([i, j]) {i=16, j=8}> params {amount = 1 : i64, dimension = 0 : i64}
// CHECK-NEXT: return %[[Y]]
func.func @rotate_leading_dimension(%x: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %0 = "enzymexla.rotate"(%x) <{amount = 1 : i32, dimension = 0 : i32}> : (tensor<16x8xf32>) -> tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

// -----

// A rotation by N - 1 along an inner dimension, with batch dimensions on
// both sides, stays in place.
// CHECK-LABEL: func.func @rotate_inner_dimension
// CHECK-SAME: (%[[X:.*]]: tensor<4x16x8xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 15 : i64, dimension = 1 : i64}
// CHECK-NOT: stablehlo.transpose
// CHECK: return %[[Y]]
func.func @rotate_inner_dimension(%x: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = "enzymexla.rotate"(%x) <{amount = 15 : i32, dimension = 1 : i32}> : (tensor<4x16x8xf32>) -> tensor<4x16x8xf32>
  return %0 : tensor<4x16x8xf32>
}

// -----

// Any element type: complex and i1.
// CHECK-LABEL: func.func @rotate_element_types
// CHECK: distributed.Term "rotate"{{.*}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
// CHECK: distributed.Term "rotate"{{.*}} : (tensor<8xi1>) -> tensor<8xi1>
func.func @rotate_element_types(%x: tensor<8xcomplex<f32>>, %p: tensor<8xi1>) -> (tensor<8xcomplex<f32>>, tensor<8xi1>) {
  %0 = "enzymexla.rotate"(%x) <{amount = 3 : i32, dimension = 0 : i32}> : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  %1 = "enzymexla.rotate"(%p) <{amount = 3 : i32, dimension = 0 : i32}> : (tensor<8xi1>) -> tensor<8xi1>
  return %0, %1 : tensor<8xcomplex<f32>>, tensor<8xi1>
}

// -----

// The `dimension` param is the rotated dimension's place in the term, which
// drops the data's dimensions of extent 1: dimension 2 here is the term's 1.
// CHECK-LABEL: func.func @rotate_after_unit_dimension
// CHECK: distributed.Term "rotate"(%{{.*}}) roles <([i, j])->([i, j]) {i=4, j=16}> params {amount = 1 : i64, dimension = 1 : i64}
func.func @rotate_after_unit_dimension(%x: tensor<4x1x16xf32>) -> tensor<4x1x16xf32> {
  %0 = "enzymexla.rotate"(%x) <{amount = 1 : i32, dimension = 2 : i32}> : (tensor<4x1x16xf32>) -> tensor<4x1x16xf32>
  return %0 : tensor<4x1x16xf32>
}

// -----

// Read through a transpose, the term takes the transpose's operand in its
// order, so the rotated dimension 0 of the transpose is the term's 1.
// CHECK-LABEL: func.func @rotate_through_transpose
// CHECK-SAME: (%[[X:.*]]: tensor<8x16xf32>)
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) roles <([i, j])->([i, j]) {i=8, j=16}> params {amount = 1 : i64, dimension = 1 : i64}
// CHECK: stablehlo.transpose %[[Y]], dims = [1, 0]
func.func @rotate_through_transpose(%x: tensor<8x16xf32>) -> tensor<16x8xf32> {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x16xf32>) -> tensor<16x8xf32>
  %0 = "enzymexla.rotate"(%t) <{amount = 1 : i32, dimension = 0 : i32}> : (tensor<16x8xf32>) -> tensor<16x8xf32>
  return %0 : tensor<16x8xf32>
}

// -----

// The spelling Oceananigans' exports carry: the slice past the first element
// and then the first element, along y of a (z, y, x) field. The import alone
// leaves it; after recognize_rotate it is a rotate by 1.
// CHECK-LABEL: func.func @rotate_spelled_as_slices
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.concatenate
// RECOGNIZED-LABEL: func.func @rotate_spelled_as_slices
// RECOGNIZED-SAME: (%[[X:.*]]: tensor<4x16x8xf32>)
// RECOGNIZED-NOT: stablehlo.concatenate
// RECOGNIZED-NOT: stablehlo.transpose
// RECOGNIZED: distributed.Term "rotate"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 1 : i64, dimension = 1 : i64}
// RECOGNIZED-NOT: stablehlo.concatenate
// RECOGNIZED-NOT: stablehlo.transpose
func.func @rotate_spelled_as_slices(%x: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = stablehlo.slice %x [0:4, 1:16, 0:8] : (tensor<4x16x8xf32>) -> tensor<4x15x8xf32>
  %1 = stablehlo.slice %x [0:4, 0:1, 0:8] : (tensor<4x16x8xf32>) -> tensor<4x1x8xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 1 : (tensor<4x15x8xf32>, tensor<4x1x8xf32>) -> tensor<4x16x8xf32>
  return %2 : tensor<4x16x8xf32>
}
