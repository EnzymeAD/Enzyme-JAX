// RUN: enzymexlamlir-opt %s --enzyme-batch --arith-raise --canonicalize | FileCheck %s

module {
  func.func private @lu_trisolve_loop(%n: tensor<i64>, %A: tensor<2x2xf64>, %b: tensor<2x1xf64>) -> tensor<2x1xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c0f = stablehlo.constant dense<0.0> : tensor<2x1xf64>
    %r:2 = "stablehlo.while"(%c0, %c0f) ({
    ^bb0(%i: tensor<i64>, %acc: tensor<2x1xf64>):
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    }, {
    ^bb0(%i: tensor<i64>, %acc: tensor<2x1xf64>):
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %out, %piv, %perm, %info = enzymexla.linalg.lu %A : (tensor<2x2xf64>) -> (tensor<2x2xf64>, tensor<2xi32>, tensor<2xi32>, tensor<i32>)
      %x = "stablehlo.triangular_solve"(%out, %b) <{left_side = true, lower = true, transpose_a = #stablehlo<transpose NO_TRANSPOSE>, unit_diagonal = true}> : (tensor<2x2xf64>, tensor<2x1xf64>) -> tensor<2x1xf64>
      %acc1 = stablehlo.add %acc, %x : tensor<2x1xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<2x1xf64>
    }) : (tensor<i64>, tensor<2x1xf64>) -> (tensor<i64>, tensor<2x1xf64>)
    return %r#1 : tensor<2x1xf64>
  }

  func.func @main() -> tensor<2x2x1xf64> {
    %n = stablehlo.constant dense<[1, 3]> : tensor<2xi64>
    %A = stablehlo.constant dense<[[[2.0, 1.0], [4.0, 3.0]], [[1.0, 0.0], [0.0, 1.0]]]> : tensor<2x2x2xf64>
    %b = stablehlo.constant dense<[[[1.0], [5.0]], [[2.0], [7.0]]]> : tensor<2x2x1xf64>
    %1 = enzyme.batch @lu_trisolve_loop(%n, %A, %b) <{batch_shape = array<i64: 2>}> : (tensor<2xi64>, tensor<2x2x2xf64>, tensor<2x2x1xf64>) -> tensor<2x2x1xf64>
    return %1 : tensor<2x2x1xf64>
  }
}

// CHECK-LABEL: func.func private @batched_lu_trisolve_loop(
// CHECK: stablehlo.while
// CHECK: stablehlo.reduce
// CHECK: stablehlo.or
// CHECK: enzymexla.linalg.lu %arg1 : (tensor<2x2x2xf64>) -> (tensor<2x2x2xf64>, tensor<2x2xi32>, tensor<2x2xi32>, tensor<2xi32>)
// CHECK: stablehlo.triangular_solve
// CHECK: stablehlo.select
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK-NOT: stablehlo.dynamic_update_slice
