// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=div_simplify;rem_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. Unsigned dividendWithinDivisor with high-bit divisor (UINT64_MAX - 1) and
// unsigned MulOp: iota(4) * 2 lies in [0, 6] < 2^64 - 2, so / -> 0, % -> x.
func.func @ui64_mul_within_divisor() -> (tensor<4xui64>, tensor<4xui64>) {
  %io = stablehlo.iota dim = 0 : tensor<4xui64>
  %c2 = stablehlo.constant dense<2> : tensor<4xui64>
  %p = stablehlo.multiply %io, %c2 : tensor<4xui64>
  %cmax = stablehlo.constant dense<18446744073709551614> : tensor<4xui64>
  %q = stablehlo.divide %p, %cmax : tensor<4xui64>
  %r = stablehlo.remainder %p, %cmax : tensor<4xui64>
  return %q, %r : tensor<4xui64>, tensor<4xui64>
}
// CHECK-LABEL: func.func @ui64_mul_within_divisor()
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<4xui64>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<4xui64>
// CHECK:         %[[IO:.+]] = stablehlo.iota dim = 0 : tensor<4xui64>
// CHECK-NEXT:    %[[P:.+]] = stablehlo.multiply %[[IO]], %[[C2]] : tensor<4xui64>
// CHECK-NEXT:    return %[[C0]], %[[P]]

// 2. Negative test: ui8 overflow in iota(4) * 100 (3 * 100 = 300 wraps to 44)
// must fall back to full ui8 range [0, 255] and NOT fold / 200 to 0.
func.func @ui8_mul_overflow_kept() -> tensor<4xui8> {
  %io = stablehlo.iota dim = 0 : tensor<4xui8>
  %c100 = stablehlo.constant dense<100> : tensor<4xui8>
  %p = stablehlo.multiply %io, %c100 : tensor<4xui8>
  %c200 = stablehlo.constant dense<200> : tensor<4xui8>
  %q = stablehlo.divide %p, %c200 : tensor<4xui8>
  return %q : tensor<4xui8>
}
// CHECK-LABEL: func.func @ui8_mul_overflow_kept()
// CHECK:         stablehlo.divide

func.func @main() {
  %q1, %r1 = func.call @ui64_mul_within_divisor() : () -> (tensor<4xui64>, tensor<4xui64>)
  check.expect_eq_const %q1, dense<0> : tensor<4xui64>
  check.expect_eq_const %r1, dense<[0, 2, 4, 6]> : tensor<4xui64>

  %q2 = func.call @ui8_mul_overflow_kept() : () -> tensor<4xui8>
  // [0, 100, 200, 44] / 200 = [0, 0, 1, 0].
  check.expect_eq_const %q2, dense<[0, 0, 1, 0]> : tensor<4xui8>
  return
}
