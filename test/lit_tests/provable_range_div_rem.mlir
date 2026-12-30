// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect

// Signed divide: a in [20, 100], b in [2, 5] => a / b in [4, 50].
func.func @signed_div_bounds(
    %a: tensor<4xi64> {enzymexla.bounds = [20 : i64, 100 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [2 : i64, 5 : i64]})
    -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %q = stablehlo.divide %a, %b : tensor<4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %c49 = stablehlo.constant dense<49> : tensor<4xi64>
  %c50 = stablehlo.constant dense<50> : tensor<4xi64>
  %ge4 = stablehlo.compare GE, %q, %c4, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %ge5 = stablehlo.compare GE, %q, %c5, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le50 = stablehlo.compare LE, %q, %c50, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le49 = stablehlo.compare LE, %q, %c49, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %ge4, %ge5, %le50, %le49 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_div_bounds
// CHECK-DAG:     %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-DAG:     %[[C5:.+]] = stablehlo.constant dense<5> : tensor<4xi64>
// CHECK-DAG:     %[[C49:.+]] = stablehlo.constant dense<49> : tensor<4xi64>
// CHECK:         %[[Q:.+]] = stablehlo.divide %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[GE5:.+]] = stablehlo.compare GE, %[[Q]], %[[C5]], SIGNED
// CHECK:         %[[LE49:.+]] = stablehlo.compare LE, %[[Q]], %[[C49]], SIGNED
// CHECK:         return %[[TRUE]], %[[GE5]], %[[TRUE]], %[[LE49]]

// Signed remainder bounded by divisor: a in [0, 1000], b in [1, 64] => r in [0, 63].
func.func @signed_rem_divisor_bound(
    %a: tensor<4xi64> {enzymexla.bounds = [0 : i64, 1000 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [1 : i64, 64 : i64]})
    -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %r = stablehlo.remainder %a, %b : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c62 = stablehlo.constant dense<62> : tensor<4xi64>
  %c63 = stablehlo.constant dense<63> : tensor<4xi64>
  %ge0 = stablehlo.compare GE, %r, %c0, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le63 = stablehlo.compare LE, %r, %c63, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le62 = stablehlo.compare LE, %r, %c62, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %ge0, %le63, %le62 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_rem_divisor_bound
// CHECK-DAG:     %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-DAG:     %[[C62:.+]] = stablehlo.constant dense<62> : tensor<4xi64>
// CHECK:         %[[R:.+]] = stablehlo.remainder %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[LE62:.+]] = stablehlo.compare LE, %[[R]], %[[C62]], SIGNED
// CHECK:         return %[[TRUE]], %[[TRUE]], %[[LE62]]

// Signed remainder bounded by dividend: a in [0, 10], b in [5, 64] => r in [0, 10].
func.func @signed_rem_dividend_bound(
    %a: tensor<4xi64> {enzymexla.bounds = [0 : i64, 10 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [5 : i64, 64 : i64]})
    -> (tensor<4xi1>, tensor<4xi1>) {
  %r = stablehlo.remainder %a, %b : tensor<4xi64>
  %c9 = stablehlo.constant dense<9> : tensor<4xi64>
  %c10 = stablehlo.constant dense<10> : tensor<4xi64>
  %le10 = stablehlo.compare LE, %r, %c10, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le9 = stablehlo.compare LE, %r, %c9, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %le10, %le9 : tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_rem_dividend_bound
// CHECK-DAG:     %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-DAG:     %[[C9:.+]] = stablehlo.constant dense<9> : tensor<4xi64>
// CHECK:         %[[R:.+]] = stablehlo.remainder %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[LE9:.+]] = stablehlo.compare LE, %[[R]], %[[C9]], SIGNED
// CHECK:         return %[[TRUE]], %[[LE9]]

// Signed remainder with dividend strictly smaller than divisor:
// a in [5, 8], b in [10, 20] => r == a in [5, 8].
func.func @signed_rem_within_divisor(
    %a: tensor<4xi64> {enzymexla.bounds = [5 : i64, 8 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [10 : i64, 20 : i64]})
    -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %r = stablehlo.remainder %a, %b : tensor<4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4xi64>
  %c6 = stablehlo.constant dense<6> : tensor<4xi64>
  %c7 = stablehlo.constant dense<7> : tensor<4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4xi64>
  %ge5 = stablehlo.compare GE, %r, %c5, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %ge6 = stablehlo.compare GE, %r, %c6, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le8 = stablehlo.compare LE, %r, %c8, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %le7 = stablehlo.compare LE, %r, %c7, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %ge5, %ge6, %le8, %le7 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @signed_rem_within_divisor
// CHECK-DAG:     %[[TRUE:.+]] = stablehlo.constant dense<true> : tensor<4xi1>
// CHECK-DAG:     %[[C6:.+]] = stablehlo.constant dense<6> : tensor<4xi64>
// CHECK-DAG:     %[[C7:.+]] = stablehlo.constant dense<7> : tensor<4xi64>
// CHECK:         %[[R:.+]] = stablehlo.remainder %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[GE6:.+]] = stablehlo.compare GE, %[[R]], %[[C6]], SIGNED
// CHECK:         %[[LE7:.+]] = stablehlo.compare LE, %[[R]], %[[C7]], SIGNED
// CHECK:         return %[[TRUE]], %[[GE6]], %[[TRUE]], %[[LE7]]

// Unsigned ui8 divide and remainder with operands >= 128 (MSB set):
// a in [128, 255], b in [128, 255] => a / b in [0, 1] (< 2),
// and a % c200 in [0, 199] (< 200).
func.func @unsigned_div_rem_msb(
    %a: tensor<4xui8> {enzymexla.bounds = [128 : ui8, 255 : ui8]},
    %b: tensor<4xui8> {enzymexla.bounds = [128 : ui8, 255 : ui8]})
    -> (tensor<4xui8>, tensor<4xui8>) {
  %q = stablehlo.divide %a, %b : tensor<4xui8>
  %c2 = stablehlo.constant dense<2> : tensor<4xui8>
  %q2 = stablehlo.divide %q, %c2 : tensor<4xui8>
  %c200 = stablehlo.constant dense<200> : tensor<4xui8>
  %r = stablehlo.remainder %a, %c200 : tensor<4xui8>
  %r2 = stablehlo.divide %r, %c200 : tensor<4xui8>
  return %q2, %r2 : tensor<4xui8>, tensor<4xui8>
}
// CHECK-LABEL: func.func @unsigned_div_rem_msb
// CHECK-NEXT:    %[[C0:.+]] = stablehlo.constant dense<0> : tensor<4xui8>
// CHECK-NEXT:    return %[[C0]], %[[C0]]

// Negative cases: signed negative dividend or potentially-zero divisor must not
// produce bounded ranges.
func.func @negative_dividend(
    %a: tensor<4xi64> {enzymexla.bounds = [-1 : i64, 10 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [1 : i64, 5 : i64]})
    -> (tensor<4xi1>, tensor<4xi1>) {
  %q = stablehlo.divide %a, %b : tensor<4xi64>
  %r = stablehlo.remainder %a, %b : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %qge0 = stablehlo.compare GE, %q, %c0, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %rge0 = stablehlo.compare GE, %r, %c0, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  return %qge0, %rge0 : tensor<4xi1>, tensor<4xi1>
}
// CHECK-LABEL: func.func @negative_dividend
// CHECK:         %[[Q:.+]] = stablehlo.divide %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[R:.+]] = stablehlo.remainder %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[QGE:.+]] = stablehlo.compare GE, %[[Q]], %{{.+}}, SIGNED
// CHECK:         %[[RGE:.+]] = stablehlo.compare GE, %[[R]], %{{.+}}, SIGNED
// CHECK:         return %[[QGE]], %[[RGE]]

func.func @possibly_zero_divisor(
    %a: tensor<4xi64> {enzymexla.bounds = [0 : i64, 10 : i64]},
    %b: tensor<4xi64> {enzymexla.bounds = [0 : i64, 5 : i64]},
    %ua: tensor<4xui8> {enzymexla.bounds = [0 : ui8, 10 : ui8]},
    %ub: tensor<4xui8> {enzymexla.bounds = [0 : ui8, 5 : ui8]})
    -> (tensor<4xi1>, tensor<4xi1>, tensor<4xui8>) {
  %q = stablehlo.divide %a, %b : tensor<4xi64>
  %r = stablehlo.remainder %a, %b : tensor<4xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4xi64>
  %c10 = stablehlo.constant dense<10> : tensor<4xi64>
  %qge0 = stablehlo.compare GE, %q, %c0, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %rle10 = stablehlo.compare LE, %r, %c10, SIGNED : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
  %ur = stablehlo.remainder %ua, %ub : tensor<4xui8>
  %c20 = stablehlo.constant dense<20> : tensor<4xui8>
  %ur2 = stablehlo.divide %ur, %c20 : tensor<4xui8>
  return %qge0, %rle10, %ur2 : tensor<4xi1>, tensor<4xi1>, tensor<4xui8>
}
// CHECK-LABEL: func.func @possibly_zero_divisor
// CHECK:         %[[Q:.+]] = stablehlo.divide %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[R:.+]] = stablehlo.remainder %arg0, %arg1{{.*}} : tensor<4xi64>
// CHECK:         %[[QGE:.+]] = stablehlo.compare GE, %[[Q]], %{{.+}}, SIGNED
// CHECK:         %[[RLE:.+]] = stablehlo.compare LE, %[[R]], %{{.+}}, SIGNED
// CHECK:         %[[UR:.+]] = stablehlo.remainder %arg2, %arg3 : tensor<4xui8>
// CHECK:         %[[UR2:.+]] = stablehlo.divide %[[UR]], %{{.+}} : tensor<4xui8>
// CHECK:         return %[[QGE]], %[[RLE]], %[[UR2]]

func.func @main() {
  %a1 = stablehlo.constant dense<[20, 25, 99, 100]> : tensor<4xi64>
  %b1 = stablehlo.constant dense<[5, 5, 2, 2]> : tensor<4xi64>
  %g4, %g5, %l50, %l49 = func.call @signed_div_bounds(%a1, %b1) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>)
  check.expect_eq_const %g4, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %g5, dense<[false, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %l50, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %l49, dense<[true, true, true, false]> : tensor<4xi1>

  %a2 = stablehlo.constant dense<[0, 62, 63, 1000]> : tensor<4xi64>
  %b2 = stablehlo.constant dense<[1, 64, 64, 64]> : tensor<4xi64>
  %rge0, %rle63, %rle62 = func.call @signed_rem_divisor_bound(%a2, %b2) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>)
  check.expect_eq_const %rge0, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %rle63, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %rle62, dense<[true, true, false, true]> : tensor<4xi1>

  %a3 = stablehlo.constant dense<[0, 5, 9, 10]> : tensor<4xi64>
  %b3 = stablehlo.constant dense<[5, 5, 64, 64]> : tensor<4xi64>
  %rle10, %rle9 = func.call @signed_rem_dividend_bound(%a3, %b3) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi1>)
  check.expect_eq_const %rle10, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %rle9, dense<[true, true, true, false]> : tensor<4xi1>

  %a4 = stablehlo.constant dense<[5, 6, 7, 8]> : tensor<4xi64>
  %b4 = stablehlo.constant dense<[10, 15, 19, 20]> : tensor<4xi64>
  %wge5, %wge6, %wle8, %wle7 = func.call @signed_rem_within_divisor(%a4, %b4) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>)
  check.expect_eq_const %wge5, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %wge6, dense<[false, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %wle8, dense<[true, true, true, true]> : tensor<4xi1>
  check.expect_eq_const %wle7, dense<[true, true, true, false]> : tensor<4xi1>

  %ua = stablehlo.constant dense<[128, 200, 254, 255]> : tensor<4xui8>
  %ub = stablehlo.constant dense<[255, 128, 128, 128]> : tensor<4xui8>
  %uq2, %ur2 = func.call @unsigned_div_rem_msb(%ua, %ub) : (tensor<4xui8>, tensor<4xui8>) -> (tensor<4xui8>, tensor<4xui8>)
  check.expect_eq_const %uq2, dense<0> : tensor<4xui8>
  check.expect_eq_const %ur2, dense<0> : tensor<4xui8>

  %an = stablehlo.constant dense<[-1, -1, 5, 10]> : tensor<4xi64>
  %bn = stablehlo.constant dense<[2, 1, 3, 5]> : tensor<4xi64>
  %nq, %nr = func.call @negative_dividend(%an, %bn) : (tensor<4xi64>, tensor<4xi64>) -> (tensor<4xi1>, tensor<4xi1>)
  check.expect_eq_const %nq, dense<[true, false, true, true]> : tensor<4xi1>
  check.expect_eq_const %nr, dense<[false, true, true, true]> : tensor<4xi1>
  return
}
