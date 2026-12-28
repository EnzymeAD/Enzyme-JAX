// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=compare_op_canon;abs_positive_simplify" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// Non-negative signed range [0, 10] bitcast to ui64 stays [0, 10].
func.func @signed_nonneg_to_unsigned(%x: tensor<4xi64> {enzymexla.bounds = [0 : i64, 10 : i64]}) -> tensor<4xi1> {
  %u = stablehlo.bitcast_convert %x : (tensor<4xi64>) -> tensor<4xui64>
  %c = stablehlo.constant dense<20> : tensor<4xui64>
  %cmp = stablehlo.compare LT, %u, %c, UNSIGNED : (tensor<4xui64>, tensor<4xui64>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_nonneg_to_unsigned(
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-NEXT: return %[[C]] : tensor<4xi1>

// Strictly negative signed range [-4, -1] bitcast to ui8 maps to [252, 255].
func.func @signed_neg_to_unsigned(%x: tensor<4xi8> {enzymexla.bounds = [-4 : i8, -1 : i8]}) -> tensor<4xi1> {
  %u = stablehlo.bitcast_convert %x : (tensor<4xi8>) -> tensor<4xui8>
  %c = stablehlo.constant dense<250> : tensor<4xui8>
  %cmp = stablehlo.compare GT, %u, %c, UNSIGNED : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_neg_to_unsigned(
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-NEXT: return %[[C]] : tensor<4xi1>

// Signed range [-1, 1] straddles zero, so bitcast to ui8 splits into {0, 1, 255}
// and must NOT be treated as a single narrow interval.
func.func @signed_straddling_zero_kept(%x: tensor<4xi8> {enzymexla.bounds = [-1 : i8, 1 : i8]}) -> tensor<4xi1> {
  %u = stablehlo.bitcast_convert %x : (tensor<4xi8>) -> tensor<4xui8>
  %c = stablehlo.constant dense<10> : tensor<4xui8>
  %cmp = stablehlo.compare LT, %u, %c, UNSIGNED : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
  return %cmp : tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_straddling_zero_kept(
// CHECK: stablehlo.compare LT

// Unsigned remainder in [0, 7] bitcast back to signed i64 stays in [0, 7],
// so compare >= 0 folds to true and abs folds away.
func.func @unsigned_rem_to_signed(%u: tensor<4xui64>) -> (tensor<4xi1>, tensor<4xi64>) {
  %eight = stablehlo.constant dense<8> : tensor<4xui64>
  %r = stablehlo.remainder %u, %eight : tensor<4xui64>
  %s = stablehlo.bitcast_convert %r : (tensor<4xui64>) -> tensor<4xi64>
  %zero = stablehlo.constant dense<0> : tensor<4xi64>
  %ge = stablehlo.compare GE, %s, %zero, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %a = stablehlo.abs %s : tensor<4xi64>
  return %ge, %a : tensor<4xi1>, tensor<4xi64>
}
// CHECK-LABEL: func.func @unsigned_rem_to_signed(
// CHECK-SAME: %[[U:.+]]: tensor<4xui64>)
// CHECK-DAG: %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-DAG: %[[EIGHT:.+]] = stablehlo.constant dense<8> : tensor<4xui64>
// CHECK: %[[R:.+]] = stablehlo.remainder %[[U]], %[[EIGHT]] : tensor<4xui64>
// CHECK: %[[S:.+]] = stablehlo.bitcast_convert %[[R]] {{.*}}: (tensor<4xui64>) -> tensor<4xi64>
// CHECK-NOT: stablehlo.compare
// CHECK-NOT: stablehlo.abs
// CHECK: return %[[TRUE]], %[[S]]

// Unsigned range [200, 250] (both sign bits set) bitcast to i8 maps to [-56, -6].
func.func @unsigned_high_to_signed(%u: tensor<4xui8> {enzymexla.bounds = [200 : ui8, 250 : ui8]}) -> tensor<4xi1> {
  %s = stablehlo.bitcast_convert %u : (tensor<4xui8>) -> tensor<4xi8>
  %zero = stablehlo.constant dense<0> : tensor<4xi8>
  %lt = stablehlo.compare LT, %s, %zero, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %lt : tensor<4xi1>
}
// CHECK-LABEL: func.func @unsigned_high_to_signed(
// CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-NEXT: return %[[C]] : tensor<4xi1>

// Unsigned range [100, 200] straddles 128, so bitcast to i8 must NOT fold < 0 or >= 0.
func.func @unsigned_straddling_sign_kept(%u: tensor<4xui8> {enzymexla.bounds = [100 : ui8, 200 : ui8]}) -> tensor<4xi1> {
  %s = stablehlo.bitcast_convert %u : (tensor<4xui8>) -> tensor<4xi8>
  %zero = stablehlo.constant dense<0> : tensor<4xi8>
  %ge = stablehlo.compare GE, %s, %zero, SIGNED : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi1>
  return %ge : tensor<4xi1>
}
// CHECK-LABEL: func.func @unsigned_straddling_sign_kept(
// CHECK: stablehlo.compare GE

// Float bitcast to int does not propagate an integer range.
func.func @float_bitcast_kept(%f: tensor<4xf32>) -> tensor<4xi1> {
  %i = stablehlo.bitcast_convert %f : (tensor<4xf32>) -> tensor<4xi32>
  %zero = stablehlo.constant dense<0> : tensor<4xi32>
  %ge = stablehlo.compare GE, %i, %zero, SIGNED : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  return %ge : tensor<4xi1>
}
// CHECK-LABEL: func.func @float_bitcast_kept(
// CHECK: stablehlo.compare GE

// Narrowing bitcast does not propagate the wider range.
func.func @narrowing_bitcast_kept(%x: tensor<2xi64> {enzymexla.bounds = [0 : i64, 10 : i64]}) -> tensor<2x2xi1> {
  %n = stablehlo.bitcast_convert %x : (tensor<2xi64>) -> tensor<2x2xi32>
  %c = stablehlo.constant dense<20> : tensor<2x2xi32>
  %lt = stablehlo.compare LT, %n, %c, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  return %lt : tensor<2x2xi1>
}
// CHECK-LABEL: func.func @narrowing_bitcast_kept(
// CHECK: stablehlo.compare LT
