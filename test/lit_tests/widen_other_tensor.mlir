// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=widen_wrap<1>;widen_extend<1>" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file | FileCheck %s

// A neighbouring slice of a different tensor is not part of the wrap, so it
// must stay in the concatenate.

// CHECK-LABEL: func.func @wrap_other
// CHECK: %[[S:.+]] = stablehlo.slice %arg1 [5:6]
// CHECK: %[[W:.+]] = "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 2 : i64, rhs = 0 : i64}>
// CHECK: stablehlo.concatenate %[[S]], %[[W]], dim = 0
func.func @wrap_other(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<11xf32> {
  %s = stablehlo.slice %y [5:6] : (tensor<8xf32>) -> tensor<1xf32>
  %w = "enzymexla.wrap"(%x) <{lhs = 2 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<10xf32>
  %c = stablehlo.concatenate %s, %w, dim = 0 : (tensor<1xf32>, tensor<10xf32>) -> tensor<11xf32>
  return %c : tensor<11xf32>
}

// -----

// CHECK-LABEL: func.func @extend_other
// CHECK: %[[S:.+]] = stablehlo.slice %arg1 [0:1]
// CHECK: %[[E:.+]] = "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 0 : i64, rhs = 1 : i64}>
// CHECK: stablehlo.concatenate %[[S]], %[[E]], dim = 0
func.func @extend_other(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<10xf32> {
  %s = stablehlo.slice %y [0:1] : (tensor<8xf32>) -> tensor<1xf32>
  %e = "enzymexla.extend"(%x) <{lhs = 0 : i64, rhs = 1 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<9xf32>
  %c = stablehlo.concatenate %s, %e, dim = 0 : (tensor<1xf32>, tensor<9xf32>) -> tensor<10xf32>
  return %c : tensor<10xf32>
}

// -----

// An extend of an empty tensor has nothing to repeat.

// CHECK-LABEL: func.func @extend_empty
// CHECK-NOT: "enzymexla.extend"
// CHECK: stablehlo.concatenate %{{.+}}, %{{.+}}, dim = 0 : (tensor<1xf32>, tensor<0xf32>) -> tensor<1xf32>
func.func @extend_empty(%x: tensor<8xf32>) -> tensor<1xf32> {
  %s = stablehlo.slice %x [3:4] : (tensor<8xf32>) -> tensor<1xf32>
  %w = stablehlo.slice %x [3:3] : (tensor<8xf32>) -> tensor<0xf32>
  %e = "enzymexla.extend"(%w) <{lhs = 0 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<0xf32>) -> tensor<0xf32>
  %c = stablehlo.concatenate %s, %e, dim = 0 : (tensor<1xf32>, tensor<0xf32>) -> tensor<1xf32>
  return %c : tensor<1xf32>
}

// -----

// The neighbour that does read the same tensor is still widened into the wrap,
// on the left...

// CHECK-LABEL: func.func @wrap_same_left
// CHECK: "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 0 : i64}>
// CHECK-NOT: stablehlo.concatenate %{{.+}}, %{{.+}}
func.func @wrap_same_left(%x: tensor<8xf32>) -> tensor<11xf32> {
  %s = stablehlo.slice %x [5:6] : (tensor<8xf32>) -> tensor<1xf32>
  %w = "enzymexla.wrap"(%x) <{lhs = 2 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<10xf32>
  %c = stablehlo.concatenate %s, %w, dim = 0 : (tensor<1xf32>, tensor<10xf32>) -> tensor<11xf32>
  return %c : tensor<11xf32>
}

// -----

// ... and on the right.

// CHECK-LABEL: func.func @wrap_same_right
// CHECK: "enzymexla.wrap"(%arg0) <{dimension = 0 : i64, lhs = 0 : i64, rhs = 3 : i64}>
// CHECK-NOT: stablehlo.concatenate %{{.+}}, %{{.+}}
func.func @wrap_same_right(%x: tensor<8xf32>) -> tensor<11xf32> {
  %w = "enzymexla.wrap"(%x) <{lhs = 0 : i64, rhs = 2 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<10xf32>
  %s = stablehlo.slice %x [2:3] : (tensor<8xf32>) -> tensor<1xf32>
  %c = stablehlo.concatenate %w, %s, dim = 0 : (tensor<10xf32>, tensor<1xf32>) -> tensor<11xf32>
  return %c : tensor<11xf32>
}

// -----

// A neighbour that is not the next element of the wrap is not widened.

// CHECK-LABEL: func.func @wrap_same_gap
// CHECK: stablehlo.concatenate
func.func @wrap_same_gap(%x: tensor<8xf32>) -> tensor<11xf32> {
  %s = stablehlo.slice %x [3:4] : (tensor<8xf32>) -> tensor<1xf32>
  %w = "enzymexla.wrap"(%x) <{lhs = 2 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<10xf32>
  %c = stablehlo.concatenate %s, %w, dim = 0 : (tensor<1xf32>, tensor<10xf32>) -> tensor<11xf32>
  return %c : tensor<11xf32>
}

// -----

// CHECK-LABEL: func.func @extend_same_left
// CHECK: "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK-NOT: stablehlo.concatenate %{{.+}}, %{{.+}}
func.func @extend_same_left(%x: tensor<8xf32>) -> tensor<10xf32> {
  %s = stablehlo.slice %x [0:1] : (tensor<8xf32>) -> tensor<1xf32>
  %e = "enzymexla.extend"(%x) <{lhs = 0 : i64, rhs = 1 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<9xf32>
  %c = stablehlo.concatenate %s, %e, dim = 0 : (tensor<1xf32>, tensor<9xf32>) -> tensor<10xf32>
  return %c : tensor<10xf32>
}

// -----

// CHECK-LABEL: func.func @extend_same_right
// CHECK: "enzymexla.extend"(%arg0) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK-NOT: stablehlo.concatenate %{{.+}}, %{{.+}}
func.func @extend_same_right(%x: tensor<8xf32>) -> tensor<10xf32> {
  %e = "enzymexla.extend"(%x) <{lhs = 1 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<9xf32>
  %s = stablehlo.slice %x [7:8] : (tensor<8xf32>) -> tensor<1xf32>
  %c = stablehlo.concatenate %e, %s, dim = 0 : (tensor<9xf32>, tensor<1xf32>) -> tensor<10xf32>
  return %c : tensor<10xf32>
}

// -----

// With the left side already repeated, the boundary element does not fold in.

// CHECK-LABEL: func.func @extend_same_left_busy
// CHECK: stablehlo.concatenate
func.func @extend_same_left_busy(%x: tensor<8xf32>) -> tensor<10xf32> {
  %s = stablehlo.slice %x [0:1] : (tensor<8xf32>) -> tensor<1xf32>
  %e = "enzymexla.extend"(%x) <{lhs = 1 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<8xf32>) -> tensor<9xf32>
  %c = stablehlo.concatenate %s, %e, dim = 0 : (tensor<1xf32>, tensor<9xf32>) -> tensor<10xf32>
  return %c : tensor<10xf32>
}

// -----

// The wrap of a slice of a tensor widens with a neighbour from that tensor,
// but not with one from another tensor.

// CHECK-LABEL: func.func @wrap_of_slice_other
// CHECK: stablehlo.concatenate
func.func @wrap_of_slice_other(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<5xf32> {
  %in = stablehlo.slice %x [2:6] : (tensor<8xf32>) -> tensor<4xf32>
  %s = stablehlo.slice %y [3:4] : (tensor<8xf32>) -> tensor<1xf32>
  %w = "enzymexla.wrap"(%in) <{lhs = 0 : i64, rhs = 0 : i64, dimension = 0 : i64}> : (tensor<4xf32>) -> tensor<4xf32>
  %c = stablehlo.concatenate %s, %w, dim = 0 : (tensor<1xf32>, tensor<4xf32>) -> tensor<5xf32>
  return %c : tensor<5xf32>
}
