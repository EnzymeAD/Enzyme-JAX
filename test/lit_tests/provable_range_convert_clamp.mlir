// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=compare_op_canon;div_simplify;rem_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. Same-width unsigned-to-signed conversion: ui8 [200, 203] converts to
// i8 [-56, -53], so `s > 100` is false and must NOT fold to true.
func.func @convert_ui8_to_i8() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xui8>
  %c200 = stablehlo.constant dense<200> : tensor<4xui8>
  %u = stablehlo.add %io, %c200 : tensor<4xui8>
  %s = stablehlo.convert %u : (tensor<4xui8>) -> tensor<4xi8>
  %c100 = stablehlo.constant dense<100> : tensor<4xi8>
  %cmp = stablehlo.compare GT, %s, %c100 : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_ui8_to_i8()
// CHECK:         stablehlo.compare GT

// 2. Signed-to-unsigned conversion followed by widening: i8 [-4, -1] converts
// to ui8 (range [0, 255]) and then i16 [0, 255], so `w < 0` folds to false
// (previously wrongly folded to true from the unclipped [-4, -1] range).
func.func @convert_i8_to_ui8_to_i16() -> tensor<4xi1> {
  %io = stablehlo.iota dim = 0 : tensor<4xi8>
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %neg = stablehlo.subtract %io, %c4 : tensor<4xi8>
  %u = stablehlo.convert %neg : (tensor<4xi8>) -> tensor<4xui8>
  %w = stablehlo.convert %u : (tensor<4xui8>) -> tensor<4xi16>
  %c0 = stablehlo.constant dense<0> : tensor<4xi16>
  %cmp = stablehlo.compare LT, %w, %c0 : (tensor<4xi16>, tensor<4xi16>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @convert_i8_to_ui8_to_i16()
// CHECK-NEXT:    %[[CF:.+]] = stablehlo.constant dense<false> : tensor<4xi1>
// CHECK-NEXT:    return %[[CF]]

// 3. Narrowing conversion whose operand range fits the destination type
// preserves the range: i64 [0, 3] -> i8 [0, 3], so `< 4` folds to true and
// `/ 4` folds to 0.
func.func @convert_narrow_in_range(%x: tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi8>) {
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %clamped = stablehlo.clamp %c0, %x, %c3 : tensor<4xi64>
  %n = stablehlo.convert %clamped : (tensor<4xi64>) -> tensor<4xi8>
  %c4 = stablehlo.constant dense<4> : tensor<4xi8>
  %cmp = stablehlo.compare LT, %n, %c4 : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  %q = stablehlo.divide %n, %c4 : tensor<4xi8>
  return %cmp, %q : tensor<4xi1>, tensor<4xi8>
}
// CHECK-LABEL: func.func @convert_narrow_in_range(
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<4xi8>
// CHECK-DAG:     %[[CT:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK:         return %[[CT]], %[[C0]]

// 4. Clamp with inverted bounds: clamp(5, x, 3) = minimum(maximum(x, 5), 3)
// equals 3 for all x, so `>= 4` folds to false (not true) and `/ 4` folds to 0.
func.func @clamp_inverted_bounds(%x: tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi64>) {
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %v = stablehlo.clamp %c5, %x, %c3 : tensor<4xi64>
  %cmp = stablehlo.compare GE, %v, %c4 : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %q = stablehlo.divide %v, %c4 : tensor<4xi64>
  return %cmp, %q : tensor<4xi1>, tensor<4xi64>
}
// CHECK-LABEL: func.func @clamp_inverted_bounds(
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<4xi64>
// CHECK-DAG:     %[[CF:.+]] = stablehlo.constant dense<false> : tensor<4xi1>
// CHECK:         return %[[CF]], %[[C0]]

// 5. Clamp tightens bounds using the operand's range: clamp(0, iota(4), 100)
// lies in [0, 3], so `< 4` folds to true and `/ 4` folds to 0.
func.func @clamp_tightens_operand_range() -> (tensor<4xi1>, tensor<4xi64>) {
  %io = stablehlo.iota dim = 0 : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c100 = stablehlo.constant dense<100> : tensor<4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %v = stablehlo.clamp %c0, %io, %c100 : tensor<4xi64>
  %cmp = stablehlo.compare LT, %v, %c4 : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %q = stablehlo.divide %v, %c4 : tensor<4xi64>
  return %cmp, %q : tensor<4xi1>, tensor<4xi64>
}
// CHECK-LABEL: func.func @clamp_tightens_operand_range()
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<4xi64>
// CHECK-DAG:     %[[CT:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK:         return %[[CT]], %[[C0]]

func.func @main() {
  %r1 = func.call @convert_ui8_to_i8() : () -> tensor<4xi1>
  check.expect_eq_const %r1, dense<false> : tensor<4xi1>

  %r2 = func.call @convert_i8_to_ui8_to_i16() : () -> tensor<4xi1>
  check.expect_eq_const %r2, dense<false> : tensor<4xi1>

  %x = stablehlo.iota dim = 0 : tensor<4xi64>
  %r3c, %r3q = func.call @convert_narrow_in_range(%x) : (tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi8>)
  check.expect_eq_const %r3c, dense<true> : tensor<4xi1>
  check.expect_eq_const %r3q, dense<0> : tensor<4xi8>

  %r4c, %r4q = func.call @clamp_inverted_bounds(%x) : (tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi64>)
  check.expect_eq_const %r4c, dense<false> : tensor<4xi1>
  check.expect_eq_const %r4q, dense<0> : tensor<4xi64>

  %r5c, %r5q = func.call @clamp_tightens_operand_range() : () -> (tensor<4xi1>, tensor<4xi64>)
  check.expect_eq_const %r5c, dense<true> : tensor<4xi1>
  check.expect_eq_const %r5q, dense<0> : tensor<4xi64>
  return
}
