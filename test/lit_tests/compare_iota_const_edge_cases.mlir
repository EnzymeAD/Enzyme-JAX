// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns=compare_iota_const_simplify --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td=patterns=compare_iota_const_simplify --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. convert(iota) on LHS must not reverse comparison direction.
func.func @convert_iota_lhs_lt() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %n = stablehlo.convert %io : (tensor<4xi64>) -> tensor<4xi8>
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %cmp = stablehlo.compare LT, %n, %c4, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_iota_lhs_lt()
// CHECK-NEXT:    %[[CT:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-NEXT:    return %[[CT]]

func.func @convert_iota_lhs_le() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %n = stablehlo.convert %io : (tensor<4xi64>) -> tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %cmp = stablehlo.compare LE, %n, %c2, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_iota_lhs_le()
// CHECK-NEXT:    %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<3xi1>
// CHECK-NEXT:    %[[FALSE:.+]] = stablehlo.constant dense<false> : tensor<1xi1>
// CHECK-NEXT:    %[[CONC:.+]] = stablehlo.concatenate %[[TRUE]], %[[FALSE]], dim = 0 : (tensor<3xi1>, tensor<1xi1>) -> tensor<4xi1>
// CHECK-NEXT:    return %[[CONC]]

// 2. convert(iota) on RHS reverses comparison direction properly: 2 >= iota <=> iota <= 2.
func.func @convert_iota_rhs_ge() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %n = stablehlo.convert %io : (tensor<4xi64>) -> tensor<4xi8>
  %c2 = stablehlo.constant dense<2> : tensor<4xi8>
  %cmp = stablehlo.compare GE, %c2, %n, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_iota_rhs_ge()
// CHECK-NEXT:    %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<3xi1>
// CHECK-NEXT:    %[[FALSE:.+]] = stablehlo.constant dense<false> : tensor<1xi1>
// CHECK-NEXT:    %[[CONC:.+]] = stablehlo.concatenate %[[TRUE]], %[[FALSE]], dim = 0 : (tensor<3xi1>, tensor<1xi1>) -> tensor<4xi1>
// CHECK-NEXT:    return %[[CONC]]

// 3. Unsigned ui64 constant with high bit set (UINT64_MAX): must not truncate to int64_t(-1).
func.func @ui64_max_lt() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xui64>
  %c = stablehlo.constant dense<18446744073709551615> : tensor<4xui64>
  %cmp = stablehlo.compare LT, %io, %c, UNSIGNED : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @ui64_max_lt()
// CHECK-NEXT:    %[[CT:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-NEXT:    return %[[CT]]

// 4. Negative test: i8 iota wraps at 128..199 -> -128..-57, so iota < 0 is NOT all false.
func.func @i8_wrap_kept() -> tensor<200xi1> {
  %io = stablehlo.iota dim = 0 : tensor<200xi8>
  %c0 = stablehlo.constant dense<0> : tensor<200xi8>
  %cmp = stablehlo.compare LT, %io, %c0, SIGNED : (tensor<200xi8>, tensor<200xi8>) -> tensor<200xi1>
  return %cmp : tensor<200xi1>
}
// CHECK-LABEL: func.func @i8_wrap_kept()
// CHECK:         stablehlo.compare LT

// 5. Negative test: narrowing convert to i1 maps 1,2,3 -> true, not [0,1,2,3].
func.func @convert_to_i1_kept() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %b = stablehlo.convert %io : (tensor<4xi64>) -> tensor<4xi1>
  %ct = stablehlo.constant dense<true> : tensor<4xi1>
  %cmp = stablehlo.compare EQ, %b, %ct, UNSIGNED : (tensor<4xi1>, tensor<4xi1>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_to_i1_kept()
// CHECK:         stablehlo.compare EQ

// 6. Unsigned ui8 extent 200 fits in ui8 [0, 255]: folds cleanly.
func.func @ui8_in_range() -> tensor<200xi1> {
  %io = stablehlo.iota dim = 0 : tensor<200xui8>
  %c150 = stablehlo.constant dense<150> : tensor<200xui8>
  %cmp = stablehlo.compare LT, %io, %c150, UNSIGNED : (tensor<200xui8>, tensor<200xui8>) -> tensor<200xi1>
  return %cmp : tensor<200xi1>
}
// CHECK-LABEL: func.func @ui8_in_range()
// CHECK-NEXT:    %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<150xi1>
// CHECK-NEXT:    %[[FALSE:.+]] = stablehlo.constant dense<false> : tensor<50xi1>
// CHECK-NEXT:    %[[CONC:.+]] = stablehlo.concatenate %[[TRUE]], %[[FALSE]], dim = 0 : (tensor<150xi1>, tensor<50xi1>) -> tensor<200xi1>
// CHECK-NEXT:    return %[[CONC]]

// 7. Full ui8 extent (256 elements: 0..255) compared against 255:
// maxOffset == 255 fits in ui8 even though extent == 256 does not.
func.func @ui8_full_range_eq_max() -> tensor<256xi1> {
  %io = stablehlo.iota dim = 0 : tensor<256xui8>
  %c255 = stablehlo.constant dense<255> : tensor<256xui8>
  %cmp = stablehlo.compare EQ, %io, %c255, UNSIGNED : (tensor<256xui8>, tensor<256xui8>) -> tensor<256xi1>
  return %cmp : tensor<256xi1>
}
// CHECK-LABEL: func.func @ui8_full_range_eq_max()
// CHECK-NEXT:    %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<1xi1>
// CHECK-NEXT:    %[[FALSE:.+]] = stablehlo.constant dense<false> : tensor<i1>
// CHECK-NEXT:    %[[PAD:.+]] = stablehlo.pad %[[TRUE]], %[[FALSE]], low = [255], high = [0], interior = [0] : (tensor<1xi1>, tensor<i1>) -> tensor<256xi1>
// CHECK-NEXT:    return %[[PAD]]

func.func @main() {
  %r1 = func.call @convert_iota_lhs_lt() : () -> tensor<4xi1>
  check.expect_eq_const %r1, dense<true> : tensor<4xi1>

  %r2 = func.call @convert_iota_lhs_le() : () -> tensor<4xi1>
  check.expect_eq_const %r2, dense<[true, true, true, false]> : tensor<4xi1>

  %r3 = func.call @convert_iota_rhs_ge() : () -> tensor<4xi1>
  check.expect_eq_const %r3, dense<[true, true, true, false]> : tensor<4xi1>

  %r4 = func.call @ui64_max_lt() : () -> tensor<4xi1>
  check.expect_eq_const %r4, dense<true> : tensor<4xi1>

  %r5 = func.call @i8_wrap_kept() : () -> tensor<200xi1>
  %r5_head = stablehlo.slice %r5 [127:129] : (tensor<200xi1>) -> tensor<2xi1>
  check.expect_eq_const %r5_head, dense<[false, true]> : tensor<2xi1>

  %r6 = func.call @convert_to_i1_kept() : () -> tensor<4xi1>
  check.expect_eq_const %r6, dense<[false, true, true, true]> : tensor<4xi1>

  %r7 = func.call @ui8_in_range() : () -> tensor<200xi1>
  %r7_mid = stablehlo.slice %r7 [149:151] : (tensor<200xi1>) -> tensor<2xi1>
  check.expect_eq_const %r7_mid, dense<[true, false]> : tensor<2xi1>

  %r8 = func.call @ui8_full_range_eq_max() : () -> tensor<256xi1>
  %r8_tail = stablehlo.slice %r8 [254:256] : (tensor<256xi1>) -> tensor<2xi1>
  check.expect_eq_const %r8_tail, dense<[false, true]> : tensor<2xi1>
  return
}
