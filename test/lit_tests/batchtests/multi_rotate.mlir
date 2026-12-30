// RUN: enzymexlamlir-opt %s --enzyme-batch --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --symbol-dce --canonicalize --enzyme-hlo-generate-td="patterns=lower_multirotate;lower_rotate" --transform-interpreter --enzyme-hlo-remove-transform --inline --canonicalize --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @multi_rotate(%x: tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>) {
    %r:3 = "enzymexla.multi_rotate"(%x) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<6x8xf32>) -> (tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>)
    return %r#0, %r#1, %r#2 : tensor<6x8xf32>, tensor<6x8xf32>, tensor<6x8xf32>
  }

  func.func private @batch_1d_caller(%x: tensor<4x6x8xf32>) -> (tensor<4x6x8xf32>, tensor<4x6x8xf32>, tensor<4x6x8xf32>) {
    %res:3 = enzyme.batch @multi_rotate(%x) <{batch_shape = array<i64: 4>}> : (tensor<4x6x8xf32>) -> (tensor<4x6x8xf32>, tensor<4x6x8xf32>, tensor<4x6x8xf32>)
    return %res#0, %res#1, %res#2 : tensor<4x6x8xf32>, tensor<4x6x8xf32>, tensor<4x6x8xf32>
  }

  func.func private @batch_2d_caller(%x: tensor<2x3x6x8xf32>) -> (tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>) {
    %res:3 = enzyme.batch @multi_rotate(%x) <{batch_shape = array<i64: 2, 3>}> : (tensor<2x3x6x8xf32>) -> (tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>)
    return %res#0, %res#1, %res#2 : tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>
  }

  // Numerical verification for stablehlo-translate --interpret. The batch
  // dimension has the size of the rotated one, such that rotating the wrong
  // one of the two is still valid.
  func.func private @multi_rotate_f64(%x: tensor<3xf64>) -> (tensor<3xf64>, tensor<3xf64>) {
    %r:2 = "enzymexla.multi_rotate"(%x) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 0 : i32}> : (tensor<3xf64>) -> (tensor<3xf64>, tensor<3xf64>)
    return %r#0, %r#1 : tensor<3xf64>, tensor<3xf64>
  }

  func.func @main() {
    %x = stablehlo.constant dense<[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]> : tensor<3x3xf64>
    %res:2 = enzyme.batch @multi_rotate_f64(%x) <{batch_shape = array<i64: 3>}> : (tensor<3x3xf64>) -> (tensor<3x3xf64>, tensor<3x3xf64>)
    %left = stablehlo.constant dense<[[2.0, 3.0, 1.0], [5.0, 6.0, 4.0], [8.0, 9.0, 7.0]]> : tensor<3x3xf64>
    check.expect_eq %res#0, %left : tensor<3x3xf64>
    check.expect_eq %res#1, %x : tensor<3x3xf64>
    return
  }
}

// The rotated dimension moves past the batch dimensions.
// CHECK-LABEL: func.func private @batched_multi_rotate(
// CHECK-SAME: %[[X:.+]]: tensor<4x6x8xf32>)
// CHECK-NEXT: %[[R:.+]]:3 = "enzymexla.multi_rotate"(%[[X]]) <{dimension = 2 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<4x6x8xf32>) -> (tensor<4x6x8xf32>, tensor<4x6x8xf32>, tensor<4x6x8xf32>)
// CHECK-NEXT: return %[[R]]#0, %[[R]]#1, %[[R]]#2

// CHECK-LABEL: func.func private @batched_multi_rotate_0(
// CHECK-SAME: %[[X:.+]]: tensor<2x3x6x8xf32>)
// CHECK-NEXT: %[[R:.+]]:3 = "enzymexla.multi_rotate"(%[[X]]) <{dimension = 3 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<2x3x6x8xf32>) -> (tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>, tensor<2x3x6x8xf32>)
// CHECK-NEXT: return %[[R]]#0, %[[R]]#1, %[[R]]#2
