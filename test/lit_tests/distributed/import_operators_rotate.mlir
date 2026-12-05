// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-import-operators %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --enzyme-hlo-generate-td="patterns=recognize_rotate" --transform-interpreter --enzyme-hlo-remove-transform --distributed-import-operators %s | FileCheck %s --check-prefix=RECOGNIZED

// distributed-import-operators reads enzymexla.rotate as a rotate term in
// place: the rotated dimension keeps its place among the batch dimensions,
// named by the `dimension` param, so no transposes surround the term. It also
// reads the slice pair and concatenate that spell a rotation of a whole
// tensor; recognize_rotate, run before the import (RECOGNIZED), raises the
// other spellings, such as a rotation of part of a tensor.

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
// and then the first element, along y of a (z, y, x) field, a rotate by 1.
// The slices go with the concatenate.
// CHECK-LABEL: func.func @sliced_rotate_by_one
// CHECK-SAME: (%[[X:.*]]: tensor<4x16x8xf32>)
// CHECK-NOT: stablehlo.slice
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 1 : i64, dimension = 1 : i64}
// CHECK-NEXT: return %[[Y]]
// RECOGNIZED-LABEL: func.func @sliced_rotate_by_one
// RECOGNIZED-SAME: (%[[X:.*]]: tensor<4x16x8xf32>)
// RECOGNIZED-NOT: stablehlo.concatenate
// RECOGNIZED-NOT: stablehlo.transpose
// RECOGNIZED: distributed.Term "rotate"(%[[X]]) roles <([i, j, k])->([i, j, k]) {i=4, j=16, k=8}> params {amount = 1 : i64, dimension = 1 : i64}
// RECOGNIZED-NEXT: return
func.func @sliced_rotate_by_one(%x: tensor<4x16x8xf32>) -> tensor<4x16x8xf32> {
  %0 = stablehlo.slice %x [0:4, 1:16, 0:8] : (tensor<4x16x8xf32>) -> tensor<4x15x8xf32>
  %1 = stablehlo.slice %x [0:4, 0:1, 0:8] : (tensor<4x16x8xf32>) -> tensor<4x1x8xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 1 : (tensor<4x15x8xf32>, tensor<4x1x8xf32>) -> tensor<4x16x8xf32>
  return %2 : tensor<4x16x8xf32>
}

// -----

// The shift the other way, the last element and then the rest: a rotate by
// N - 1.
// CHECK-LABEL: func.func @sliced_rotate_by_extent_minus_one
// CHECK-SAME: (%[[X:.*]]: tensor<16x8xf32>)
// CHECK-NOT: stablehlo.slice
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) roles <([i, j])->([i, j]) {i=16, j=8}> params {amount = 15 : i64, dimension = 0 : i64}
// CHECK-NEXT: return %[[Y]]
func.func @sliced_rotate_by_extent_minus_one(%x: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %0 = stablehlo.slice %x [15:16, 0:8] : (tensor<16x8xf32>) -> tensor<1x8xf32>
  %1 = stablehlo.slice %x [0:15, 0:8] : (tensor<16x8xf32>) -> tensor<15x8xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<1x8xf32>, tensor<15x8xf32>) -> tensor<16x8xf32>
  return %2 : tensor<16x8xf32>
}

// -----

// A diagonal neighbour: a rotate along x of a rotate along y, each pair
// read as its own term.
// CHECK-LABEL: func.func @sliced_rotate_nested
// CHECK-SAME: (%[[X:.*]]: tensor<16x8xf32>)
// CHECK-NOT: stablehlo.slice
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) {{.*}} params {amount = 1 : i64, dimension = 0 : i64}
// CHECK: %[[Z:.*]] = distributed.Term "rotate"(%[[Y]]) {{.*}} params {amount = 7 : i64, dimension = 1 : i64}
// CHECK-NEXT: return %[[Z]]
func.func @sliced_rotate_nested(%x: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %0 = stablehlo.slice %x [1:16, 0:8] : (tensor<16x8xf32>) -> tensor<15x8xf32>
  %1 = stablehlo.slice %x [0:1, 0:8] : (tensor<16x8xf32>) -> tensor<1x8xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15x8xf32>, tensor<1x8xf32>) -> tensor<16x8xf32>
  %3 = stablehlo.slice %2 [0:16, 7:8] : (tensor<16x8xf32>) -> tensor<16x1xf32>
  %4 = stablehlo.slice %2 [0:16, 0:7] : (tensor<16x8xf32>) -> tensor<16x7xf32>
  %5 = stablehlo.concatenate %3, %4, dim = 1 : (tensor<16x1xf32>, tensor<16x7xf32>) -> tensor<16x8xf32>
  return %5 : tensor<16x8xf32>
}

// -----

// A slice of the pair that something else also uses stays for that user.
// CHECK-LABEL: func.func @sliced_rotate_shared_slice
// CHECK-SAME: (%[[X:.*]]: tensor<16xf32>)
// CHECK: %[[HEAD:.*]] = stablehlo.slice %[[X]] [0:1]
// CHECK-NOT: stablehlo.slice
// CHECK: %[[Y:.*]] = distributed.Term "rotate"(%[[X]]) {{.*}} params {amount = 1 : i64, dimension = 0 : i64}
// CHECK-NEXT: return %[[Y]], %[[HEAD]]
func.func @sliced_rotate_shared_slice(%x: tensor<16xf32>) -> (tensor<16xf32>, tensor<1xf32>) {
  %0 = stablehlo.slice %x [1:16] : (tensor<16xf32>) -> tensor<15xf32>
  %1 = stablehlo.slice %x [0:1] : (tensor<16xf32>) -> tensor<1xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15xf32>, tensor<1xf32>) -> tensor<16xf32>
  return %2, %1 : tensor<16xf32>, tensor<1xf32>
}

// -----

// The two halves in order: the tensor itself, no rotation.
// CHECK-LABEL: func.func @negative_sliced_halves_in_order
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.concatenate
func.func @negative_sliced_halves_in_order(%x: tensor<16xf32>) -> tensor<16xf32> {
  %0 = stablehlo.slice %x [0:15] : (tensor<16xf32>) -> tensor<15xf32>
  %1 = stablehlo.slice %x [15:16] : (tensor<16xf32>) -> tensor<1xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15xf32>, tensor<1xf32>) -> tensor<16xf32>
  return %2 : tensor<16xf32>
}

// -----

// Slices of two tensors.
// CHECK-LABEL: func.func @negative_sliced_two_tensors
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.concatenate
func.func @negative_sliced_two_tensors(%x: tensor<16xf32>, %y: tensor<16xf32>) -> tensor<16xf32> {
  %0 = stablehlo.slice %x [1:16] : (tensor<16xf32>) -> tensor<15xf32>
  %1 = stablehlo.slice %y [0:1] : (tensor<16xf32>) -> tensor<1xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15xf32>, tensor<1xf32>) -> tensor<16xf32>
  return %2 : tensor<16xf32>
}

// -----

// A pair taking every other column: a rotation of a strided part of the
// tensor, not of the tensor.
// CHECK-LABEL: func.func @negative_sliced_strided
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.concatenate
func.func @negative_sliced_strided(%x: tensor<16x8xf32>) -> tensor<16x4xf32> {
  %0 = stablehlo.slice %x [1:16, 0:8:2] : (tensor<16x8xf32>) -> tensor<15x4xf32>
  %1 = stablehlo.slice %x [0:1, 0:8:2] : (tensor<16x8xf32>) -> tensor<1x4xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<15x4xf32>, tensor<1x4xf32>) -> tensor<16x4xf32>
  return %2 : tensor<16x4xf32>
}

// -----

// Rotations of part of the rotated dimension: of x[1:16], whose head doesn't
// start at 0, and of x[0:15], whose tail doesn't reach the end.
// CHECK-LABEL: func.func @negative_sliced_rotate_of_part_along_dimension
// CHECK-NOT: distributed.Term
// CHECK: return
func.func @negative_sliced_rotate_of_part_along_dimension(%x: tensor<16xf32>) -> (tensor<15xf32>, tensor<15xf32>) {
  %0 = stablehlo.slice %x [2:16] : (tensor<16xf32>) -> tensor<14xf32>
  %1 = stablehlo.slice %x [1:2] : (tensor<16xf32>) -> tensor<1xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<14xf32>, tensor<1xf32>) -> tensor<15xf32>
  %3 = stablehlo.slice %x [1:15] : (tensor<16xf32>) -> tensor<14xf32>
  %4 = stablehlo.slice %x [0:1] : (tensor<16xf32>) -> tensor<1xf32>
  %5 = stablehlo.concatenate %3, %4, dim = 0 : (tensor<14xf32>, tensor<1xf32>) -> tensor<15xf32>
  return %2, %5 : tensor<15xf32>, tensor<15xf32>
}

// -----

// A pair with an empty half, k = 0 or k = N: the tensor itself.
// CHECK-LABEL: func.func @negative_sliced_empty_half
// CHECK-NOT: distributed.Term
// CHECK: return
func.func @negative_sliced_empty_half(%x: tensor<16xf32>) -> (tensor<16xf32>, tensor<16xf32>) {
  %0 = stablehlo.slice %x [0:16] : (tensor<16xf32>) -> tensor<16xf32>
  %1 = stablehlo.slice %x [0:0] : (tensor<16xf32>) -> tensor<0xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 0 : (tensor<16xf32>, tensor<0xf32>) -> tensor<16xf32>
  %3 = stablehlo.slice %x [16:16] : (tensor<16xf32>) -> tensor<0xf32>
  %4 = stablehlo.concatenate %3, %0, dim = 0 : (tensor<0xf32>, tensor<16xf32>) -> tensor<16xf32>
  return %2, %4 : tensor<16xf32>, tensor<16xf32>
}

// -----

// A rotation of the first two rows: the import alone leaves it, and
// recognize_rotate raises it to a rotate of their slice.
// CHECK-LABEL: func.func @negative_sliced_rotate_of_part
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.concatenate
// RECOGNIZED-LABEL: func.func @negative_sliced_rotate_of_part
// RECOGNIZED: %[[PART:.*]] = stablehlo.slice %{{.*}} [0:2, 0:16]
// RECOGNIZED: distributed.Term "rotate"(%[[PART]]) {{.*}} params {amount = 1 : i64, dimension = 1 : i64}
func.func @negative_sliced_rotate_of_part(%x: tensor<4x16xf32>) -> tensor<2x16xf32> {
  %0 = stablehlo.slice %x [0:2, 1:16] : (tensor<4x16xf32>) -> tensor<2x15xf32>
  %1 = stablehlo.slice %x [0:2, 0:1] : (tensor<4x16xf32>) -> tensor<2x1xf32>
  %2 = stablehlo.concatenate %0, %1, dim = 1 : (tensor<2x15xf32>, tensor<2x1xf32>) -> tensor<2x16xf32>
  return %2 : tensor<2x16xf32>
}
