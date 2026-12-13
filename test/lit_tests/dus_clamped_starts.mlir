// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dus_dus_concat<1>;dus_slice_simplify<1>;dus_dus<1>;slice_of_dynamic_update<1>;slice_dus_to_concat<1>;dus_dynamic_slice_simplify<1>;dusdus_to_duspad<1>;dusdus_to_dusextend<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// Start indices outside the operand clamp. Each case below has a start that
// the pattern must place where the operation does.

// The starts 3 and 4 clamp to 3, so the updates overlap and are not adjacent.
// CHECK-LABEL: func.func @dus_dus_concat_out_of_range
// CHECK-NOT: stablehlo.concatenate
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1
// CHECK-NOT: stablehlo.dynamic_update_slice
func.func @dus_dus_concat_out_of_range(%x: tensor<4xf32>, %u1: tensor<1xf32>, %u2: tensor<1xf32>) -> tensor<4xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c4 : (tensor<4xf32>, tensor<1xf32>, tensor<i64>) -> tensor<4xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c3 : (tensor<4xf32>, tensor<1xf32>, tensor<i64>) -> tensor<4xf32>
  return %d1 : tensor<4xf32>
}

// -----

// Both negative or zero starts clamp to 0; the updates are not adjacent.
// CHECK-LABEL: func.func @dus_dus_concat_negative
// CHECK-NOT: stablehlo.concatenate
// CHECK: stablehlo.dynamic_update_slice %arg0, %arg1
// CHECK-NOT: stablehlo.dynamic_update_slice
func.func @dus_dus_concat_negative(%x: tensor<4xf32>, %u1: tensor<2xf32>, %u2: tensor<2xf32>) -> tensor<4xf32> {
  %a = stablehlo.constant dense<0> : tensor<i64>
  %b = stablehlo.constant dense<-1> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %b : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %a : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  return %d1 : tensor<4xf32>
}

// -----

// Starts -3 and -2 clamp to 0 and 0, so the outer update lands on the first element.
// CHECK-LABEL: func.func @dus_dus_negative_starts
// CHECK: %[[IN:.+]] = stablehlo.dynamic_update_slice %arg2, %arg1, %{{.+}}
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[IN]]
func.func @dus_dus_negative_starts(%x: tensor<5xf32>, %u1: tensor<1xf32>, %u2: tensor<3xf32>) -> tensor<5xf32> {
  %a = stablehlo.constant dense<-2> : tensor<i64>
  %b = stablehlo.constant dense<-3> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %b : (tensor<5xf32>, tensor<3xf32>, tensor<i64>) -> tensor<5xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %a : (tensor<5xf32>, tensor<1xf32>, tensor<i64>) -> tensor<5xf32>
  return %d1 : tensor<5xf32>
}

// -----

// The update at start 3 writes at 2, so element 3 is its second element.
// CHECK-LABEL: func.func @slice_of_dus_clamped
// CHECK: stablehlo.slice %arg1 [1:2]
func.func @slice_of_dus_clamped(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<1xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c3 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.slice %d [3:4] : (tensor<4xf32>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// -----

// The update at start 3 writes at 2.
// CHECK-LABEL: func.func @slice_dus_to_concat_clamped
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [1:2]
// CHECK: stablehlo.concatenate %[[H]], %arg1, dim = 0
func.func @slice_dus_to_concat_clamped(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<3xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c3 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.slice %d [1:4] : (tensor<4xf32>) -> tensor<3xf32>
  return %s : tensor<3xf32>
}

// -----

// The update and the slice clamp the shared runtime start differently.
// CHECK-LABEL: func.func @dus_dynamic_slice_shared_start
// CHECK: stablehlo.dynamic_update_slice
// CHECK: stablehlo.dynamic_slice
func.func @dus_dynamic_slice_shared_start(%x: tensor<4xf32>, %u: tensor<2xf32>, %v: tensor<i64>) -> tensor<1xf32> {
  %d = stablehlo.dynamic_update_slice %x, %u, %v : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.dynamic_slice %d, %v, sizes = [1] : (tensor<4xf32>, tensor<i64>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// -----

// The update at start 3 writes at 2, so the slice at 2 reads its first element.
// CHECK-LABEL: func.func @dus_dynamic_slice_clamped_constant
// CHECK: stablehlo.dynamic_update_slice
// CHECK: stablehlo.dynamic_slice
func.func @dus_dynamic_slice_clamped_constant(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<1xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c3 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.dynamic_slice %d, %c2, sizes = [1] : (tensor<4xf32>, tensor<i64>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// -----

// A negative start writes at 0: the slice of the result is the update spliced
// into the matching slice of the operand.
// CHECK-LABEL: func.func @slice_of_dus_negative
// CHECK: stablehlo.slice %arg1 [1:2]
func.func @slice_of_dus_negative(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<1xf32> {
  %cm = stablehlo.constant dense<-2> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %cm : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.slice %d [1:2] : (tensor<4xf32>) -> tensor<1xf32>
  return %s : tensor<1xf32>
}

// -----

// A slice that the clamped update does not reach reads the operand.
// CHECK-LABEL: func.func @slice_of_dus_clear
// CHECK: stablehlo.slice %arg0 [0:2]
func.func @slice_of_dus_clear(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<2xf32> {
  %c9 = stablehlo.constant dense<9> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c9 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.slice %d [0:2] : (tensor<4xf32>) -> tensor<2xf32>
  return %s : tensor<2xf32>
}

// -----

// The same start and size on a slice and the update in range give back the
// update.
// CHECK-LABEL: func.func @dus_dynamic_slice_same
// CHECK: return %arg1
func.func @dus_dynamic_slice_same(%x: tensor<4xf32>, %u: tensor<2xf32>, %v: tensor<i64>) -> tensor<2xf32> {
  %d = stablehlo.dynamic_update_slice %x, %u, %v : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.dynamic_slice %d, %v, sizes = [2] : (tensor<4xf32>, tensor<i64>) -> tensor<2xf32>
  return %s : tensor<2xf32>
}

// -----

// Adjacent in range updates are still joined.
// CHECK-LABEL: func.func @dus_dus_concat_in_range
// CHECK: %[[C:.+]] = stablehlo.concatenate %arg1, %arg2, dim = 0
// CHECK: stablehlo.dynamic_update_slice %arg0, %[[C]]
func.func @dus_dus_concat_in_range(%x: tensor<5xf32>, %u1: tensor<2xf32>, %u2: tensor<2xf32>) -> tensor<5xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %d2 = stablehlo.dynamic_update_slice %x, %u2, %c3 : (tensor<5xf32>, tensor<2xf32>, tensor<i64>) -> tensor<5xf32>
  %d1 = stablehlo.dynamic_update_slice %d2, %u1, %c1 : (tensor<5xf32>, tensor<2xf32>, tensor<i64>) -> tensor<5xf32>
  return %d1 : tensor<5xf32>
}

// -----

// The update that a start of 3 moves to 2 follows the element 1 of the operand.
// CHECK-LABEL: func.func @dus_slice_clamped
// CHECK: %[[H:.+]] = stablehlo.slice %arg0 [1:2]
// CHECK: stablehlo.concatenate %[[H]], %arg1, dim = 0
func.func @dus_slice_clamped(%x: tensor<4xf32>, %u: tensor<2xf32>) -> tensor<3xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %d = stablehlo.dynamic_update_slice %x, %u, %c3 : (tensor<4xf32>, tensor<2xf32>, tensor<i64>) -> tensor<4xf32>
  %s = stablehlo.slice %d [1:4] : (tensor<4xf32>) -> tensor<3xf32>
  return %s : tensor<3xf32>
}

// -----

// Two zero updates, in range, with a gap between them are one padded update.
// CHECK-LABEL: func.func @duspad_in_range
// CHECK: stablehlo.pad
func.func @duspad_in_range(%x: tensor<6x10x4xf32>) -> tensor<6x10x4xf32> {
  %u = stablehlo.constant dense<0.0> : tensor<2x1x4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %cn = stablehlo.constant dense<8> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %x, %u, %c1, %c1, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u, %c1, %cn, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  return %d2 : tensor<6x10x4xf32>
}

// -----

// The start 30 clamps to 9, so the updates are not separated by a gap.
// CHECK-LABEL: func.func @duspad_out_of_range
// CHECK-NOT: stablehlo.pad
// CHECK-COUNT-2: stablehlo.dynamic_update_slice
func.func @duspad_out_of_range(%x: tensor<6x10x4xf32>) -> tensor<6x10x4xf32> {
  %u = stablehlo.constant dense<0.0> : tensor<2x1x4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %cn = stablehlo.constant dense<30> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %x, %u, %c1, %c1, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u, %c1, %cn, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  return %d2 : tensor<6x10x4xf32>
}

// -----

// The start -3 clamps to 0.
// CHECK-LABEL: func.func @duspad_negative
// CHECK-NOT: stablehlo.pad
// CHECK-COUNT-2: stablehlo.dynamic_update_slice
func.func @duspad_negative(%x: tensor<6x10x4xf32>) -> tensor<6x10x4xf32> {
  %u = stablehlo.constant dense<0.0> : tensor<2x1x4xf32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %cn = stablehlo.constant dense<-3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %x, %u, %c1, %c1, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u, %c1, %cn, %c0 : (tensor<6x10x4xf32>, tensor<2x1x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x10x4xf32>
  return %d2 : tensor<6x10x4xf32>
}

// -----

// Boundary copies written in range are one extend.
// CHECK-LABEL: func.func @dusextend_in_range
// CHECK: "enzymexla.extend"(%{{.+}}) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
func.func @dusextend_in_range(%x: tensor<20x4xf32>) -> tensor<20x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %ca = stablehlo.constant dense<7> : tensor<i32>
  %cb = stablehlo.constant dense<12> : tensor<i32>
  %s1 = stablehlo.slice %x [8:9, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d1 = stablehlo.dynamic_update_slice %x, %s1, %ca, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  %s2 = stablehlo.slice %x [11:12, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %s2, %cb, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  return %d2 : tensor<20x4xf32>
}

// -----

// The start 40 clamps to 19.
// CHECK-LABEL: func.func @dusextend_out_of_range
// CHECK-NOT: enzymexla.extend
// CHECK-COUNT-2: stablehlo.dynamic_update_slice
func.func @dusextend_out_of_range(%x: tensor<20x4xf32>) -> tensor<20x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %ca = stablehlo.constant dense<7> : tensor<i32>
  %cb = stablehlo.constant dense<40> : tensor<i32>
  %s1 = stablehlo.slice %x [8:9, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d1 = stablehlo.dynamic_update_slice %x, %s1, %ca, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  %s2 = stablehlo.slice %x [11:12, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %s2, %cb, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  return %d2 : tensor<20x4xf32>
}

// -----

// The start -3 clamps to 0.
// CHECK-LABEL: func.func @dusextend_negative
// CHECK-NOT: enzymexla.extend
// CHECK-COUNT-2: stablehlo.dynamic_update_slice
func.func @dusextend_negative(%x: tensor<20x4xf32>) -> tensor<20x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %ca = stablehlo.constant dense<-3> : tensor<i32>
  %cb = stablehlo.constant dense<12> : tensor<i32>
  %s1 = stablehlo.slice %x [8:9, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d1 = stablehlo.dynamic_update_slice %x, %s1, %ca, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  %s2 = stablehlo.slice %x [11:12, 0:4] : (tensor<20x4xf32>) -> tensor<1x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %s2, %cb, %c0 : (tensor<20x4xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<20x4xf32>
  return %d2 : tensor<20x4xf32>
}
