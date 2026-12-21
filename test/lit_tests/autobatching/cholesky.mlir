// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=cholesky_slice_to_batch;concat_insert_dim_cholesky" --transform-interpreter --enzyme-hlo-remove-transform --canonicalize | FileCheck %s --check-prefix=TD

module {
  func.func @while_chol(%A: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %init = stablehlo.constant dense<0.0> : tensor<4x2x2xf64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x2xf64>
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
      %x = stablehlo.cholesky %Ar, lower = true : tensor<2x2xf64>
      %xr = stablehlo.reshape %x : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %xr, %i, %c0, %c0 : (tensor<4x2x2xf64>, tensor<1x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x2xf64>
    }
    return %r#1 : tensor<4x2x2xf64>
  }

  func.func @parallel_while_chol(%A: tensor<4x2x2xf64>, %init: tensor<4x2x2xf64>) -> tensor<4x2x2xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %acc = %init) : tensor<i64>, tensor<4x2x2xf64> attributes {enzymexla.parallel}
    cond {
      %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %i1 = stablehlo.add %i, %c1 : tensor<i64>
      %As = stablehlo.dynamic_slice %A, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
      %Ar = stablehlo.reshape %As : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
      %x = stablehlo.cholesky %Ar, lower = true : tensor<2x2xf64>
      %xr = stablehlo.reshape %x : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
      %acc1 = stablehlo.dynamic_update_slice %acc, %xr, %i, %c0, %c0 : (tensor<4x2x2xf64>, tensor<1x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xf64>
      stablehlo.return %i1, %acc1 : tensor<i64>, tensor<4x2x2xf64>
    }
    return %r#1 : tensor<4x2x2xf64>
  }

  func.func @slice_to_batch_chol(%A: tensor<2x2x2xf64>) -> (tensor<2x2xf64>, tensor<2x2xf64>) {
    %s0 = stablehlo.slice %A [0:1, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %s1 = stablehlo.slice %A [1:2, 0:2, 0:2] : (tensor<2x2x2xf64>) -> tensor<1x2x2xf64>
    %r0 = stablehlo.reshape %s0 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %r1 = stablehlo.reshape %s1 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %x0 = stablehlo.cholesky %r0, lower = true : tensor<2x2xf64>
    %x1 = stablehlo.cholesky %r1, lower = true : tensor<2x2xf64>
    return %x0, %x1 : tensor<2x2xf64>, tensor<2x2xf64>
  }

  func.func @concat_chol(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> tensor<2x2x2xf64> {
    %x0 = stablehlo.cholesky %a0, lower = true : tensor<2x2xf64>
    %x1 = stablehlo.cholesky %a1, lower = true : tensor<2x2xf64>
    %r0 = stablehlo.reshape %x0 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %r1 = stablehlo.reshape %x1 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2x2xf64>, tensor<1x2x2xf64>) -> tensor<2x2x2xf64>
    return %c : tensor<2x2x2xf64>
  }

  func.func @concat_chol_mismatch(%a0: tensor<2x2xf64>, %a1: tensor<2x2xf64>) -> tensor<2x2x2xf64> {
    %x0 = stablehlo.cholesky %a0, lower = true : tensor<2x2xf64>
    %x1 = stablehlo.cholesky %a1 : tensor<2x2xf64>
    %r0 = stablehlo.reshape %x0 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %r1 = stablehlo.reshape %x1 : (tensor<2x2xf64>) -> tensor<1x2x2xf64>
    %c = stablehlo.concatenate %r0, %r1, dim = 0 : (tensor<1x2x2xf64>, tensor<1x2x2xf64>) -> tensor<2x2x2xf64>
    return %c : tensor<2x2x2xf64>
  }
}

// CHECK-LABEL: func.func @while_chol(%arg0: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         stablehlo.cholesky %arg0, lower = true : tensor<4x2x2xf64>
// CHECK-NOT:     stablehlo.while

// CHECK-LABEL: func.func @parallel_while_chol(%arg0: tensor<4x2x2xf64>, %arg1: tensor<4x2x2xf64>) -> tensor<4x2x2xf64>
// CHECK-NOT:     stablehlo.while
// CHECK:         stablehlo.cholesky %{{.*}}, lower = true : tensor<4x2x2xf64>
// CHECK:         "stablehlo.scatter"
// CHECK-NOT:     stablehlo.while

// TD-LABEL: func.func @slice_to_batch_chol(%arg0: tensor<2x2x2xf64>)
// TD-NEXT:    stablehlo.cholesky %arg0, lower = true : tensor<2x2x2xf64>
// TD-NOT:     stablehlo.cholesky

// TD-LABEL: func.func @concat_chol(
// TD:         stablehlo.cholesky %{{.*}}, lower = true : tensor<2x2x2xf64>
// TD-NOT:     stablehlo.cholesky

// TD-LABEL: func.func @concat_chol_mismatch(
// TD:         stablehlo.cholesky %arg0, lower = true : tensor<2x2xf64>
// TD:         stablehlo.cholesky %arg1 : tensor<2x2xf64>
