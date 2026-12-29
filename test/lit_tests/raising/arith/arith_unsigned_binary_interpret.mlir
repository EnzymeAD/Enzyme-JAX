// RUN: enzymexlamlir-opt %s --arith-raise | stablehlo-translate - --interpret
// RUN: enzymexlamlir-opt %s --arith-raise --enzyme-hlo-opt | stablehlo-translate - --interpret

func.func @unsigned(%a: tensor<4xi8>, %b: tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>) {
  %0 = arith.divui %a, %b : tensor<4xi8>
  %1 = arith.remui %a, %b : tensor<4xi8>
  %2 = arith.maxui %a, %b : tensor<4xi8>
  %3 = arith.minui %a, %b : tensor<4xi8>
  return %0, %1, %2, %3 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>
}

// The same ops on operands declared non-negative, which raise to signed ops.
func.func @unsigned_nonneg(%a: tensor<4xi8> {enzymexla.bounds = [0 : i8, 127 : i8]}, %b: tensor<4xi8> {enzymexla.bounds = [1 : i8, 127 : i8]}) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>) {
  %0 = arith.divui %a, %b : tensor<4xi8>
  %1 = arith.remui %a, %b : tensor<4xi8>
  %2 = arith.maxui %a, %b : tensor<4xi8>
  %3 = arith.minui %a, %b : tensor<4xi8>
  return %0, %1, %2, %3 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>
}

func.func @boolean(%a: tensor<2xi1>, %b: tensor<2xi1>) -> (tensor<2xi1>, tensor<2xi1>, tensor<2xi1>, tensor<2xi1>) {
  %0 = arith.divui %a, %b : tensor<2xi1>
  %1 = arith.remui %a, %b : tensor<2xi1>
  %2 = arith.maxui %a, %b : tensor<2xi1>
  %3 = arith.minui %a, %b : tensor<2xi1>
  return %0, %1, %2, %3 : tensor<2xi1>, tensor<2xi1>, tensor<2xi1>, tensor<2xi1>
}

func.func @chained_unsigned_const(%a: tensor<4xi8> {enzymexla.bounds = [0 : i8, 127 : i8]}) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>) {
  %c5 = stablehlo.constant dense<5> : tensor<4xui8>
  %c200 = stablehlo.constant dense<200> : tensor<4xui8>
  %ua = stablehlo.bitcast_convert %a : (tensor<4xi8>) -> tensor<4xui8>
  %d1 = stablehlo.divide %ua, %c5 : tensor<4xui8>
  %r2 = stablehlo.remainder %d1, %c5 : tensor<4xui8>
  %d2 = stablehlo.divide %d1, %c5 : tensor<4xui8>
  %mx = stablehlo.maximum %d2, %c200 : tensor<4xui8>
  %out_r2 = stablehlo.bitcast_convert %r2 : (tensor<4xui8>) -> tensor<4xi8>
  %out_d2 = stablehlo.bitcast_convert %d2 : (tensor<4xui8>) -> tensor<4xi8>
  %out_mx = stablehlo.bitcast_convert %mx : (tensor<4xui8>) -> tensor<4xi8>
  return %out_r2, %out_d2, %out_mx : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>
}

func.func @main() {
  // As unsigned integers, a is [200, 100, 255, 7] and b is [2, 150, 16, 128].
  %a = stablehlo.constant dense<[-56, 100, -1, 7]> : tensor<4xi8>
  %b = stablehlo.constant dense<[2, -106, 16, -128]> : tensor<4xi8>
  %div, %rem, %max, %min = func.call @unsigned(%a, %b) : (tensor<4xi8>, tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>)
  check.expect_eq_const %div, dense<[100, 0, 15, 0]> : tensor<4xi8>
  check.expect_eq_const %rem, dense<[0, 100, 15, 7]> : tensor<4xi8>
  check.expect_eq_const %max, dense<[-56, -106, -1, -128]> : tensor<4xi8>
  check.expect_eq_const %min, dense<[2, 100, 16, 7]> : tensor<4xi8>

  %c = stablehlo.constant dense<[127, 100, 7, 0]> : tensor<4xi8>
  %d = stablehlo.constant dense<[2, 127, 7, 5]> : tensor<4xi8>
  %div2, %rem2, %max2, %min2 = func.call @unsigned_nonneg(%c, %d) : (tensor<4xi8>, tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>)
  check.expect_eq_const %div2, dense<[63, 0, 1, 0]> : tensor<4xi8>
  check.expect_eq_const %rem2, dense<[1, 100, 0, 0]> : tensor<4xi8>
  check.expect_eq_const %max2, dense<[127, 127, 7, 5]> : tensor<4xi8>
  check.expect_eq_const %min2, dense<[2, 100, 7, 0]> : tensor<4xi8>

  %ba = stablehlo.constant dense<[false, true]> : tensor<2xi1>
  %bb = stablehlo.constant dense<[true, true]> : tensor<2xi1>
  %bdiv, %brem, %bmax, %bmin = func.call @boolean(%ba, %bb) : (tensor<2xi1>, tensor<2xi1>) -> (tensor<2xi1>, tensor<2xi1>, tensor<2xi1>, tensor<2xi1>)
  check.expect_eq_const %bdiv, dense<[false, true]> : tensor<2xi1>
  check.expect_eq_const %brem, dense<[false, false]> : tensor<2xi1>
  check.expect_eq_const %bmax, dense<[true, true]> : tensor<2xi1>
  check.expect_eq_const %bmin, dense<[false, true]> : tensor<2xi1>

  %r2, %d2, %mx = func.call @chained_unsigned_const(%c) : (tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>)
  check.expect_eq_const %r2, dense<[0, 0, 1, 0]> : tensor<4xi8>
  check.expect_eq_const %d2, dense<[5, 4, 0, 0]> : tensor<4xi8>
  check.expect_eq_const %mx, dense<[-56, -56, -56, -56]> : tensor<4xi8>
  return
}
