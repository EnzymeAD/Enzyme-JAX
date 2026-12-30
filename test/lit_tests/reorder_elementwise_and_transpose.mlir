// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reorder_elementwise_and_transpose<16>;reshape_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s

// Transposes move down while reshapes move up, so the two patterns terminate
// when applied together.

func.func @reshape_up(%x: tensor<4x3xf64>) -> tensor<12xf64> {
  %n = stablehlo.negate %x : tensor<4x3xf64>
  %r = stablehlo.reshape %n : (tensor<4x3xf64>) -> tensor<12xf64>
  return %r : tensor<12xf64>
}

// CHECK-LABEL: func.func @reshape_up(
// CHECK-SAME: %[[X:[^ ,:)]+]]: tensor<4x3xf64>)
// CHECK-NEXT: %[[R:[^ ,:)]+]] = stablehlo.reshape %[[X]] : (tensor<4x3xf64>) -> tensor<12xf64>
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[R]] : tensor<12xf64>
// CHECK-NEXT: return %[[N]]

func.func @transpose_down(%x: tensor<4x3xf64>) -> tensor<3x4xf64> {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x3xf64>) -> tensor<3x4xf64>
  %n = stablehlo.negate %t : tensor<3x4xf64>
  return %n : tensor<3x4xf64>
}

// CHECK-LABEL: func.func @transpose_down(
// CHECK-SAME: %[[X:[^ ,:)]+]]: tensor<4x3xf64>)
// CHECK-NEXT: %[[N:[^ ,:)]+]] = stablehlo.negate %[[X]] : tensor<4x3xf64>
// CHECK-NEXT: %[[T:[^ ,:)]+]] = stablehlo.transpose %[[N]], dims = [1, 0] : (tensor<4x3xf64>) -> tensor<3x4xf64>
// CHECK-NEXT: return %[[T]]
