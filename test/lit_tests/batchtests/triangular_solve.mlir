// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise | stablehlo-translate - --interpret

module {
  func.func private @trisolve(%A: tensor<2x2xf64>, %b: tensor<2x1xf64>) -> tensor<2x1xf64> {
    %x = "stablehlo.triangular_solve"(%A, %b) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
    return %x : tensor<2x1xf64>
  }

  func.func @main() {
    %A = stablehlo.constant dense<[[[1.0, 0.0], [2.0, 1.0]], [[1.0, 0.0], [3.0, 1.0]]]> : tensor<2x2x2xf64>
    %b = stablehlo.constant dense<[[[1.0], [5.0]], [[2.0], [10.0]]]> : tensor<2x2x1xf64>
    %x = enzyme.batch @trisolve(%A, %b) <{batch_shape = array<i64: 2>}> : (tensor<2x2x2xf64>, tensor<2x2x1xf64>) -> tensor<2x2x1xf64>
    check.expect_eq_const %x, dense<[[[1.0], [3.0]], [[2.0], [4.0]]]> : tensor<2x2x1xf64>
    return
  }
}

// CHECK-LABEL: func.func private @batched_trisolve(
// CHECK-NEXT:    %{{.*}} = stablehlo.triangular_solve %arg0, %arg1, left_side = true, lower = true, unit_diagonal = true, transpose_a = NO_TRANSPOSE : (tensor<2x2x2xf64>, tensor<2x2x1xf64>) -> tensor<2x2x1xf64>
// CHECK-NEXT:    return
// CHECK-NOT:     stablehlo.dynamic_slice
// CHECK-NOT:     stablehlo.dynamic_update_slice
