// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns=clamp_iota_const_simplify --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. Standard integer cases: in-range, all-below-min, all-above-max.
func.func @int_in_range() -> tensor<4xi64> {
  %min = stablehlo.constant dense<0> : tensor<4xi64>
  %max = stablehlo.constant dense<5> : tensor<4xi64>
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %r = stablehlo.clamp %min, %io, %max : tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @int_in_range()
// CHECK-NEXT:    %[[IO:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK-NEXT:    return %[[IO]]

func.func @int_below_min() -> tensor<4xi64> {
  %min = stablehlo.constant dense<5> : tensor<4xi64>
  %max = stablehlo.constant dense<10> : tensor<4xi64>
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %r = stablehlo.clamp %min, %io, %max : tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @int_below_min()
// CHECK-NEXT:    %[[C5:.+]] = stablehlo.constant dense<5> : tensor<4xi64>
// CHECK-NEXT:    return %[[C5]]

// 2. Inverted bounds (min > max): clamp(5, x, 3) = min(max(x, 5), 3) = 3, NOT 5.
func.func @int_inverted_bounds() -> tensor<4xi64> {
  %min = stablehlo.constant dense<5> : tensor<4xi64>
  %max = stablehlo.constant dense<3> : tensor<4xi64>
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %r = stablehlo.clamp %min, %io, %max : tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @int_inverted_bounds()
// CHECK-NEXT:    %[[C3:.+]] = stablehlo.constant dense<3> : tensor<4xi64>
// CHECK-NEXT:    return %[[C3]]

// 3. Scalar bounds (rank-0) must broadcast to the result tensor type rather than
// replacing a ranked result with a rank-0 value.
func.func @scalar_bounds_below_min() -> tensor<4xi64> {
  %min = stablehlo.constant dense<5> : tensor<i64>
  %max = stablehlo.constant dense<10> : tensor<i64>
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %r = stablehlo.clamp %min, %io, %max : (tensor<i64>, tensor<4xi64>, tensor<i64>) -> tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @scalar_bounds_below_min()
// CHECK-NEXT:    %[[C5:.+]] = stablehlo.constant dense<5> : tensor<4xi64>
// CHECK-NEXT:    return %[[C5]]

func.func @scalar_bounds_inverted_float() -> tensor<4xf64> {
  %min = stablehlo.constant dense<5.0> : tensor<f64>
  %max = stablehlo.constant dense<3.0> : tensor<f64>
  %io = stablehlo.iota dim = 0 : tensor<4xf64>
  %r = stablehlo.clamp %min, %io, %max : (tensor<f64>, tensor<4xf64>, tensor<f64>) -> tensor<4xf64>
  return %r : tensor<4xf64>
}
// CHECK-LABEL: func.func @scalar_bounds_inverted_float()
// CHECK-NEXT:    %[[C3:.+]] = stablehlo.constant dense<3.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    return %[[C3]]

// 4. Unsigned ui8 bounds >= 128 must use unsigned comparison (not sign-extended).
func.func @ui8_high_bounds() -> tensor<4xui8> {
  %min = stablehlo.constant dense<200> : tensor<4xui8>
  %max = stablehlo.constant dense<250> : tensor<4xui8>
  %io = stablehlo.iota dim = 0 : tensor<4xui8>
  %r = stablehlo.clamp %min, %io, %max : tensor<4xui8>
  return %r : tensor<4xui8>
}
// CHECK-LABEL: func.func @ui8_high_bounds()
// CHECK-NEXT:    %[[C200:.+]] = stablehlo.constant dense<200> : tensor<4xui8>
// CHECK-NEXT:    return %[[C200]]

// Unsigned operand whose range upper bound has the top bit set (255u8) must
// stay unsigned (not be reinterpreted as -1i8 <= 200u8).
func.func @ui8_unbounded_kept(%x: tensor<4xui8>) -> tensor<4xui8> {
  %min = stablehlo.constant dense<200> : tensor<4xui8>
  %max = stablehlo.constant dense<250> : tensor<4xui8>
  %r = stablehlo.clamp %min, %x, %max : tensor<4xui8>
  return %r : tensor<4xui8>
}
// CHECK-LABEL: func.func @ui8_unbounded_kept
// CHECK:         stablehlo.clamp

// Unsigned operand in [251, 254] (top bit set) clamped to [100, 200] -> 200.
func.func @ui8_high_operand_above_max() -> tensor<4xui8> {
  %min = stablehlo.constant dense<100> : tensor<4xui8>
  %max = stablehlo.constant dense<200> : tensor<4xui8>
  %c251 = stablehlo.constant dense<251> : tensor<4xui8>
  %io = stablehlo.iota dim = 0 : tensor<4xui8>
  %x = stablehlo.add %io, %c251 : tensor<4xui8>
  %r = stablehlo.clamp %min, %x, %max : tensor<4xui8>
  return %r : tensor<4xui8>
}
// CHECK-LABEL: func.func @ui8_high_operand_above_max()
// CHECK-NEXT:    %[[C200:.+]] = stablehlo.constant dense<200> : tensor<4xui8>
// CHECK-NEXT:    return %[[C200]]

// 5. Large i64 values > 2^53 must not lose precision via double conversion:
// 2^53 + [0..3] clamped to [2^53 + 1, 2^53 + 7] clamps element 0, so clamp stays.
func.func @i64_large_precision_kept() -> tensor<4xi64> {
  %base = stablehlo.constant dense<9007199254740992> : tensor<4xi64>
  %min = stablehlo.constant dense<9007199254740993> : tensor<4xi64>
  %max = stablehlo.constant dense<9007199254740999> : tensor<4xi64>
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %x = stablehlo.add %io, %base : tensor<4xi64>
  %r = stablehlo.clamp %min, %x, %max : tensor<4xi64>
  return %r : tensor<4xi64>
}
// CHECK-LABEL: func.func @i64_large_precision_kept()
// CHECK:         stablehlo.clamp

// 6. Float NaN bounds must propagate NaN rather than folding to the other bound.
func.func @float_nan_min_kept() -> tensor<4xf64> {
  %nan = stablehlo.constant dense<0x7FF8000000000000> : tensor<4xf64>
  %c4 = stablehlo.constant dense<4.0> : tensor<4xf64>
  %max = stablehlo.constant dense<3.0> : tensor<4xf64>
  %io = stablehlo.iota dim = 0 : tensor<4xf64>
  %x = stablehlo.add %io, %c4 : tensor<4xf64>
  %r = stablehlo.clamp %nan, %x, %max : tensor<4xf64>
  return %r : tensor<4xf64>
}
// CHECK-LABEL: func.func @float_nan_min_kept()
// CHECK:         stablehlo.clamp

func.func @float_nan_max_kept() -> tensor<4xf64> {
  %min = stablehlo.constant dense<5.0> : tensor<4xf64>
  %nan = stablehlo.constant dense<0x7FF8000000000000> : tensor<4xf64>
  %io = stablehlo.iota dim = 0 : tensor<4xf64>
  %r = stablehlo.clamp %min, %io, %nan : tensor<4xf64>
  return %r : tensor<4xf64>
}
// CHECK-LABEL: func.func @float_nan_max_kept()
// CHECK:         stablehlo.clamp

// 7. Float signed zeros: -0.0 < +0.0 under IEEE-754 minimum/maximum.
// clamp(-0.0, iota(4) - 2.0, +0.0) produces [-0.0, -0.0, +0.0, +0.0] and must NOT fold to +0.0.
func.func @float_signed_zero_kept() -> tensor<4xf64> {
  %min = stablehlo.constant dense<-0.0> : tensor<4xf64>
  %max = stablehlo.constant dense<0.0> : tensor<4xf64>
  %c2 = stablehlo.constant dense<2.0> : tensor<4xf64>
  %io = stablehlo.iota dim = 0 : tensor<4xf64>
  %x = stablehlo.subtract %io, %c2 : tensor<4xf64>
  %r = stablehlo.clamp %min, %x, %max : tensor<4xf64>
  return %r : tensor<4xf64>
}
// CHECK-LABEL: func.func @float_signed_zero_kept()
// CHECK:         stablehlo.clamp

// clamp(+0.0, iota(4), 5.0) is in-range and folds to iota(4).
func.func @float_in_range() -> tensor<4xf64> {
  %min = stablehlo.constant dense<0.0> : tensor<4xf64>
  %max = stablehlo.constant dense<5.0> : tensor<4xf64>
  %io = stablehlo.iota dim = 0 : tensor<4xf64>
  %r = stablehlo.clamp %min, %io, %max : tensor<4xf64>
  return %r : tensor<4xf64>
}
// CHECK-LABEL: func.func @float_in_range()
// CHECK-NEXT:    %[[IO:.+]] = stablehlo.iota dim = 0 : tensor<4xf64>
// CHECK-NEXT:    return %[[IO]]

func.func @main() {
  %r1 = func.call @int_in_range() : () -> tensor<4xi64>
  check.expect_eq_const %r1, dense<[0, 1, 2, 3]> : tensor<4xi64>

  %r2 = func.call @int_below_min() : () -> tensor<4xi64>
  check.expect_eq_const %r2, dense<5> : tensor<4xi64>

  %r3 = func.call @int_inverted_bounds() : () -> tensor<4xi64>
  check.expect_eq_const %r3, dense<3> : tensor<4xi64>

  %r4 = func.call @scalar_bounds_below_min() : () -> tensor<4xi64>
  check.expect_eq_const %r4, dense<5> : tensor<4xi64>

  %r5 = func.call @scalar_bounds_inverted_float() : () -> tensor<4xf64>
  check.expect_eq_const %r5, dense<3.0> : tensor<4xf64>

  %r6 = func.call @ui8_high_bounds() : () -> tensor<4xui8>
  check.expect_eq_const %r6, dense<200> : tensor<4xui8>

  %u_in = stablehlo.constant dense<[0, 150, 220, 255]> : tensor<4xui8>
  %r6b = func.call @ui8_unbounded_kept(%u_in) : (tensor<4xui8>) -> tensor<4xui8>
  check.expect_eq_const %r6b, dense<[200, 200, 220, 250]> : tensor<4xui8>

  %r6c = func.call @ui8_high_operand_above_max() : () -> tensor<4xui8>
  check.expect_eq_const %r6c, dense<200> : tensor<4xui8>

  %r7 = func.call @i64_large_precision_kept() : () -> tensor<4xi64>
  check.expect_eq_const %r7, dense<[9007199254740993, 9007199254740993, 9007199254740994, 9007199254740995]> : tensor<4xi64>

  %r8 = func.call @float_nan_min_kept() : () -> tensor<4xf64>
  %r8_nan = stablehlo.compare NE, %r8, %r8 : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
  check.expect_eq_const %r8_nan, dense<true> : tensor<4xi1>

  %r9 = func.call @float_nan_max_kept() : () -> tensor<4xf64>
  %r9_nan = stablehlo.compare NE, %r9, %r9 : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
  check.expect_eq_const %r9_nan, dense<true> : tensor<4xi1>

  %r10 = func.call @float_signed_zero_kept() : () -> tensor<4xf64>
  %r10_bits = stablehlo.bitcast_convert %r10 : (tensor<4xf64>) -> tensor<4xi64>
  check.expect_eq_const %r10_bits, dense<[-9223372036854775808, -9223372036854775808, 0, 0]> : tensor<4xi64>

  %r11 = func.call @float_in_range() : () -> tensor<4xf64>
  check.expect_eq_const %r11, dense<[0.0, 1.0, 2.0, 3.0]> : tensor<4xf64>
  return
}
