// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=select_compare_to_minmax" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

func.func @select_lt_to_max(%x: tensor<5xi64>) -> tensor<5xi64> {
  %c1 = stablehlo.constant dense<1> : tensor<5xi64>
  %lt = stablehlo.compare LT, %x, %c1 : (tensor<5xi64>, tensor<5xi64>) -> tensor<5xi1>
  %r = stablehlo.select %lt, %c1, %x : tensor<5xi1>, tensor<5xi64>
  return %r : tensor<5xi64>
}
// CHECK-LABEL: func.func @select_lt_to_max(%arg0: tensor<5xi64>) -> tensor<5xi64>
// CHECK-NEXT:    %c = stablehlo.constant dense<1> : tensor<5xi64>
// CHECK-NEXT:    %0 = stablehlo.maximum %c, %arg0 : tensor<5xi64>
// CHECK-NEXT:    return %0 : tensor<5xi64>

func.func @select_gt_to_min(%x: tensor<5xi64>) -> tensor<5xi64> {
  %c3 = stablehlo.constant dense<3> : tensor<5xi64>
  %gt = stablehlo.compare GT, %x, %c3 : (tensor<5xi64>, tensor<5xi64>) -> tensor<5xi1>
  %r = stablehlo.select %gt, %c3, %x : tensor<5xi1>, tensor<5xi64>
  return %r : tensor<5xi64>
}
// CHECK-LABEL: func.func @select_gt_to_min(%arg0: tensor<5xi64>) -> tensor<5xi64>
// CHECK-NEXT:    %c = stablehlo.constant dense<3> : tensor<5xi64>
// CHECK-NEXT:    %0 = stablehlo.minimum %c, %arg0 : tensor<5xi64>
// CHECK-NEXT:    return %0 : tensor<5xi64>

func.func @select_le_to_min(%a: tensor<4xi64>, %b: tensor<4xi64>) -> tensor<4xi64> {
  %le = stablehlo.compare LE, %a, %b : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %r = stablehlo.select %le, %a, %b : tensor<4xi1>, tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @select_le_to_min(%arg0: tensor<4xi64>, %arg1: tensor<4xi64>) -> tensor<4xi64>
// CHECK-NEXT:    %0 = stablehlo.minimum %arg0, %arg1 : tensor<4xi64>
// CHECK-NEXT:    return %0 : tensor<4xi64>

func.func @select_broadcast_pred(%a: tensor<4xi64>) -> tensor<4x3xi64> {
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c0_2d = stablehlo.constant dense<0> : tensor<4x3xi64>
  %cmp = stablehlo.compare LT, %a, %c0 : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %pb = stablehlo.broadcast_in_dim %cmp, dims = [0] : (tensor<4xi1>) -> tensor<4x3xi1>
  %ab = stablehlo.broadcast_in_dim %a, dims = [0] : (tensor<4xi64>) -> tensor<4x3xi64>
  %r = stablehlo.select %pb, %c0_2d, %ab : tensor<4x3xi1>, tensor<4x3xi64>
  return %r : tensor<4x3xi64>
}
// CHECK-LABEL: func.func @select_broadcast_pred(%arg0: tensor<4xi64>) -> tensor<4x3xi64>
// CHECK-NOT:     stablehlo.select
// CHECK:         stablehlo.maximum

// Scalar rank-0 predicate selecting broadcasted operands.
func.func @select_scalar_pred(%a: tensor<i64>) -> tensor<4xi64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c0_1d = stablehlo.constant dense<0> : tensor<4xi64>
  %cmp = stablehlo.compare LT, %a, %c0 : (tensor<i64>, tensor<i64>) -> tensor<i1>
  %ab = stablehlo.broadcast_in_dim %a, dims = [] : (tensor<i64>) -> tensor<4xi64>
  %r = stablehlo.select %cmp, %c0_1d, %ab : tensor<i1>, tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @select_scalar_pred(%arg0: tensor<i64>) -> tensor<4xi64>
// CHECK-NOT:     stablehlo.select
// CHECK:         stablehlo.maximum

// Negative test: UNSIGNED compare on signed i64 must NOT rewrite to signed max.
func.func @select_unsigned_cmp_on_signed_kept(%x: tensor<4xi64>) -> tensor<4xi64> {
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %lt = stablehlo.compare LT, %x, %c0, UNSIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %r = stablehlo.select %lt, %c0, %x : tensor<4xi1>, tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @select_unsigned_cmp_on_signed_kept
// CHECK:         stablehlo.select

// Negative test: float select must NOT rewrite (NaN / -0.0 semantics differ).
func.func @select_float_kept(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %lt = stablehlo.compare LT, %a, %b : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %r = stablehlo.select %lt, %b, %a : tensor<4xi1>, tensor<4xf32>
  return %r : tensor<4xf32>
}
// CHECK-LABEL: func.func @select_float_kept
// CHECK:         stablehlo.select

// Unsigned compare on ui64 IS valid to rewrite to unsigned maximum.
func.func @select_unsigned_on_ui64(%x: tensor<4xui64>) -> tensor<4xui64> {
  %c2 = stablehlo.constant dense<2> : tensor<4xui64>
  %lt = stablehlo.compare LT, %x, %c2, UNSIGNED : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xi1>
  %r = stablehlo.select %lt, %c2, %x : tensor<4xi1>, tensor<4xui64>
  return %r : tensor<4xui64>
}
// CHECK-LABEL: func.func @select_unsigned_on_ui64
// CHECK-NOT:     stablehlo.select
// CHECK:         stablehlo.maximum

func.func @main() {
  %x = stablehlo.constant dense<[-2, 0, 1, 3, 5]> : tensor<5xi64>
  %r1 = func.call @select_lt_to_max(%x) : (tensor<5xi64>) -> tensor<5xi64>
  check.expect_eq_const %r1, dense<[1, 1, 1, 3, 5]> : tensor<5xi64>

  %r2 = func.call @select_gt_to_min(%x) : (tensor<5xi64>) -> tensor<5xi64>
  check.expect_eq_const %r2, dense<[-2, 0, 1, 3, 3]> : tensor<5xi64>

  %u = stablehlo.constant dense<[0, 1, 2, 5]> : tensor<4xui64>
  %ru = func.call @select_unsigned_on_ui64(%u) : (tensor<4xui64>) -> tensor<4xui64>
  check.expect_eq_const %ru, dense<[2, 2, 2, 5]> : tensor<4xui64>

  %neg = stablehlo.constant dense<-3> : tensor<i64>
  %rs = func.call @select_scalar_pred(%neg) : (tensor<i64>) -> tensor<4xi64>
  check.expect_eq_const %rs, dense<[0, 0, 0, 0]> : tensor<4xi64>
  return
}
