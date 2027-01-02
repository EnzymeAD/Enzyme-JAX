// RUN: enzymexlamlir-opt %s --auto-batching --canonicalize | FileCheck %s

// all results lifted out of a constant-trip while loop
func.func @while_eig_real(%arg0: tensor<4x2x2xf64>) -> (tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %init0 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2xcomplex<f64>>
  %init1 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2x2xcomplex<f64>>
  %init2 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2x2xcomplex<f64>>
  %init3 = stablehlo.constant dense<0> : tensor<4xi32>
  %r:5 = stablehlo.while(%i = %c0, %acc0 = %init0, %acc1 = %init1, %acc2 = %init2, %acc3 = %init3) : tensor<i64>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
  cond {
    %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    %s0 = stablehlo.dynamic_slice %arg0, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xf64>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xf64>
    %x0 = stablehlo.reshape %s0 : (tensor<1x2x2xf64>) -> tensor<2x2xf64>
    %y:4 = enzymexla.linalg.eig %x0 : (tensor<2x2xf64>) -> (tensor<2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<i32>)
    %u0 = stablehlo.reshape %y#0 : (tensor<2xcomplex<f64>>) -> tensor<1x2xcomplex<f64>>
    %new0 = stablehlo.dynamic_update_slice %acc0, %u0, %i, %c0 : (tensor<4x2xcomplex<f64>>, tensor<1x2xcomplex<f64>>, tensor<i64>, tensor<i64>) -> tensor<4x2xcomplex<f64>>
    %u1 = stablehlo.reshape %y#1 : (tensor<2x2xcomplex<f64>>) -> tensor<1x2x2xcomplex<f64>>
    %new1 = stablehlo.dynamic_update_slice %acc1, %u1, %i, %c0, %c0 : (tensor<4x2x2xcomplex<f64>>, tensor<1x2x2xcomplex<f64>>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xcomplex<f64>>
    %u2 = stablehlo.reshape %y#2 : (tensor<2x2xcomplex<f64>>) -> tensor<1x2x2xcomplex<f64>>
    %new2 = stablehlo.dynamic_update_slice %acc2, %u2, %i, %c0, %c0 : (tensor<4x2x2xcomplex<f64>>, tensor<1x2x2xcomplex<f64>>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xcomplex<f64>>
    %u3 = stablehlo.reshape %y#3 : (tensor<i32>) -> tensor<1xi32>
    %new3 = stablehlo.dynamic_update_slice %acc3, %u3, %i : (tensor<4xi32>, tensor<1xi32>, tensor<i64>) -> tensor<4xi32>
    stablehlo.return %next, %new0, %new1, %new2, %new3 : tensor<i64>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
  }
  return %r#1, %r#2, %r#3, %r#4 : tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
}

// CHECK-LABEL: func.func @while_eig_real(
// CHECK-NOT: stablehlo.while
// CHECK: enzymexla.linalg.eig %arg0 : (tensor<4x2x2xf64>) -> (tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NOT: stablehlo.while
// CHECK-NOT: enzymexla.linalg.eig

// all results lifted out of a constant-trip while loop
func.func @while_eig_complex(%arg0: tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %init0 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2xcomplex<f64>>
  %init1 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2x2xcomplex<f64>>
  %init2 = stablehlo.constant dense<(0.0, 0.0)> : tensor<4x2x2xcomplex<f64>>
  %init3 = stablehlo.constant dense<0> : tensor<4xi32>
  %r:5 = stablehlo.while(%i = %c0, %acc0 = %init0, %acc1 = %init1, %acc2 = %init2, %acc3 = %init3) : tensor<i64>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
  cond {
    %p = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %p : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i64>
    %s0 = stablehlo.dynamic_slice %arg0, %i, %c0, %c0, sizes = [1, 2, 2] : (tensor<4x2x2xcomplex<f64>>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<1x2x2xcomplex<f64>>
    %x0 = stablehlo.reshape %s0 : (tensor<1x2x2xcomplex<f64>>) -> tensor<2x2xcomplex<f64>>
    %y:4 = enzymexla.linalg.eig %x0 : (tensor<2x2xcomplex<f64>>) -> (tensor<2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<2x2xcomplex<f64>>, tensor<i32>)
    %u0 = stablehlo.reshape %y#0 : (tensor<2xcomplex<f64>>) -> tensor<1x2xcomplex<f64>>
    %new0 = stablehlo.dynamic_update_slice %acc0, %u0, %i, %c0 : (tensor<4x2xcomplex<f64>>, tensor<1x2xcomplex<f64>>, tensor<i64>, tensor<i64>) -> tensor<4x2xcomplex<f64>>
    %u1 = stablehlo.reshape %y#1 : (tensor<2x2xcomplex<f64>>) -> tensor<1x2x2xcomplex<f64>>
    %new1 = stablehlo.dynamic_update_slice %acc1, %u1, %i, %c0, %c0 : (tensor<4x2x2xcomplex<f64>>, tensor<1x2x2xcomplex<f64>>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xcomplex<f64>>
    %u2 = stablehlo.reshape %y#2 : (tensor<2x2xcomplex<f64>>) -> tensor<1x2x2xcomplex<f64>>
    %new2 = stablehlo.dynamic_update_slice %acc2, %u2, %i, %c0, %c0 : (tensor<4x2x2xcomplex<f64>>, tensor<1x2x2xcomplex<f64>>, tensor<i64>, tensor<i64>, tensor<i64>) -> tensor<4x2x2xcomplex<f64>>
    %u3 = stablehlo.reshape %y#3 : (tensor<i32>) -> tensor<1xi32>
    %new3 = stablehlo.dynamic_update_slice %acc3, %u3, %i : (tensor<4xi32>, tensor<1xi32>, tensor<i64>) -> tensor<4xi32>
    stablehlo.return %next, %new0, %new1, %new2, %new3 : tensor<i64>, tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
  }
  return %r#1, %r#2, %r#3, %r#4 : tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>
}

// CHECK-LABEL: func.func @while_eig_complex(
// CHECK-NOT: stablehlo.while
// CHECK: enzymexla.linalg.eig %arg0 : (tensor<4x2x2xcomplex<f64>>) -> (tensor<4x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4x2x2xcomplex<f64>>, tensor<4xi32>)
// CHECK-NOT: stablehlo.while
// CHECK-NOT: enzymexla.linalg.eig
