// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s --check-prefix=LOWER
// RUN: enzymexlamlir-opt %s --lower-enzymexla-math="backend=tpu" | FileCheck %s --check-prefix=TPU
// RUN: enzymexlamlir-opt %s --lower-enzymexla-math --chlo-legalize-to-stablehlo | stablehlo-translate - --interpret

func.func @apply_hypot_f32(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
  %0 = enzymexla.math.hypot %arg0, %arg1 : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

func.func @apply_hypot_f64(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>) -> tensor<4xf64> {
  %0 = enzymexla.math.hypot %arg0, %arg1 : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
  return %0 : tensor<4xf64>
}

func.func @apply_hypot_f16(%arg0: tensor<4xf16>, %arg1: tensor<4xf16>) -> tensor<4xf16> {
  %0 = enzymexla.math.hypot %arg0, %arg1 : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

func.func @apply_hypot_bf16(%arg0: tensor<4xbf16>, %arg1: tensor<4xbf16>) -> tensor<4xbf16> {
  %0 = enzymexla.math.hypot %arg0, %arg1 : (tensor<4xbf16>, tensor<4xbf16>) -> tensor<4xbf16>
  return %0 : tensor<4xbf16>
}

func.func @apply_hypot_f8(%arg0: tensor<4xf8E4M3FN>, %arg1: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
  %0 = enzymexla.math.hypot %arg0, %arg1 : (tensor<4xf8E4M3FN>, tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN>
  return %0 : tensor<4xf8E4M3FN>
}

func.func @main() {
  // f32 Tests
  // Elements:
  // [0]: Standard case: hypot(3.0, 4.0) = 5.0
  // [1]: Zero edge case: hypot(-0.0, -0.0) = 0.0
  // [2]: Overflow boundary case: hypot(large, large) where large = floatmax/2 = 1.70141173e38.
  //      Expected: large * sqrt(2) = 2.40615945e38. Naive x^2 + y^2 would overflow to infinity.
  // [3]: Underflow boundary case: hypot(small, small) where small = 1.0e-30.
  //      Expected: small * sqrt(2) = 1.41421356e-30. Naive x^2 + y^2 would underflow to zero.
  %x_f32 = stablehlo.constant dense<[3.0, -0.0, 1.70141173e38, 1.0e-30]> : tensor<4xf32>
  %y_f32 = stablehlo.constant dense<[4.0, -0.0, 1.70141173e38, 1.0e-30]> : tensor<4xf32>
  %expected_f32 = stablehlo.constant dense<[5.0, 0.0, 2.40615945e38, 1.41421356e-30]> : tensor<4xf32>

  %res_f32 = func.call @apply_hypot_f32(%x_f32, %y_f32) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  check.expect_almost_eq %res_f32, %expected_f32 : tensor<4xf32>

  // f64 Tests
  // Elements:
  // [0]: Standard case: hypot(3.0, 4.0) = 5.0
  // [1]: Zero edge case: hypot(-0.0, -0.0) = 0.0
  // [2]: Overflow boundary case: hypot(large, large) where large = floatmax/2 = 8.988465674311579e307.
  //      Expected: large * sqrt(2) = 1.2711610061536462e308. Naive x^2 + y^2 would overflow to infinity.
  // [3]: Underflow boundary case: hypot(small, small) where small = 1.0e-300.
  //      Expected: small * sqrt(2) = 1.414213562373095e-300. Naive x^2 + y^2 would underflow to zero.
  %x_f64 = stablehlo.constant dense<[3.0, -0.0, 8.988465674311579e307, 1.0e-300]> : tensor<4xf64>
  %y_f64 = stablehlo.constant dense<[4.0, -0.0, 8.988465674311579e307, 1.0e-300]> : tensor<4xf64>
  %expected_f64 = stablehlo.constant dense<[5.0, 0.0, 1.2711610061536462e308, 1.414213562373095e-300]> : tensor<4xf64>

  %res_f64 = func.call @apply_hypot_f64(%x_f64, %y_f64) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
  check.expect_almost_eq %res_f64, %expected_f64 : tensor<4xf64>

  // f16 Tests: standard, zero, overflow-avoiding (3e4, 4e4 -> 5e4), underflow-avoiding (3e-5, 4e-5 -> 5e-5).
  %x_f16 = stablehlo.constant dense<[3.0, 0.0, 3.0e4, 3.0e-5]> : tensor<4xf16>
  %y_f16 = stablehlo.constant dense<[4.0, -0.0, 4.0e4, 4.0e-5]> : tensor<4xf16>
  %expected_f16 = stablehlo.constant dense<[5.0, 0.0, 5.0e4, 5.0e-5]> : tensor<4xf16>
  %res_f16 = func.call @apply_hypot_f16(%x_f16, %y_f16) : (tensor<4xf16>, tensor<4xf16>) -> tensor<4xf16>
  check.expect_almost_eq %res_f16, %expected_f16 : tensor<4xf16>

  // bf16 Tests: standard, zero, overflow-avoiding (3*2^120, 4*2^120 -> 5*2^120),
  // underflow-avoiding (3*2^-100, 4*2^-100 -> 5*2^-100).
  %x_bf16 = stablehlo.constant dense<[3.0, 0.0, 3.98768399e36, 2.36658272e-30]> : tensor<4xbf16>
  %y_bf16 = stablehlo.constant dense<[4.0, -0.0, 5.31691198e36, 3.15544362e-30]> : tensor<4xbf16>
  %expected_bf16 = stablehlo.constant dense<[5.0, 0.0, 6.64613998e36, 3.94430453e-30]> : tensor<4xbf16>
  %res_bf16 = func.call @apply_hypot_bf16(%x_bf16, %y_bf16) : (tensor<4xbf16>, tensor<4xbf16>) -> tensor<4xbf16>
  check.expect_almost_eq %res_bf16, %expected_bf16 : tensor<4xbf16>

  // Infinite arguments: hypot(inf, inf), hypot(inf, nan), hypot(-inf, 3) and
  // hypot(3, -inf) are all +inf.
  %x_inf_f32 = stablehlo.constant dense<[0x7F800000, 0x7F800000, 0xFF800000, 3.0]> : tensor<4xf32>
  %y_inf_f32 = stablehlo.constant dense<[0x7F800000, 0x7FC00000, 3.0, 0xFF800000]> : tensor<4xf32>
  %expected_inf_f32 = stablehlo.constant dense<0x7F800000> : tensor<4xf32>
  %res_inf_f32 = func.call @apply_hypot_f32(%x_inf_f32, %y_inf_f32) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  check.expect_eq %res_inf_f32, %expected_inf_f32 : tensor<4xf32>

  %x_inf_f64 = stablehlo.constant dense<[0x7FF0000000000000, 0x7FF0000000000000, 0xFFF0000000000000, 3.0]> : tensor<4xf64>
  %y_inf_f64 = stablehlo.constant dense<[0x7FF0000000000000, 0x7FF8000000000000, 3.0, 0xFFF0000000000000]> : tensor<4xf64>
  %expected_inf_f64 = stablehlo.constant dense<0x7FF0000000000000> : tensor<4xf64>
  %res_inf_f64 = func.call @apply_hypot_f64(%x_inf_f64, %y_inf_f64) : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
  check.expect_eq %res_inf_f64, %expected_inf_f64 : tensor<4xf64>

  // NaN arguments without infinity propagate NaN, including next to zero.
  %x_nan_f32 = stablehlo.constant dense<[0.0, 0x7FC00000, 3.0, 0x7FC00000]> : tensor<4xf32>
  %y_nan_f32 = stablehlo.constant dense<[0x7FC00000, 0.0, 0x7FC00000, 3.0]> : tensor<4xf32>
  %res_nan_f32 = func.call @apply_hypot_f32(%x_nan_f32, %y_nan_f32) : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
  %is_nan_f32 = stablehlo.compare NE, %res_nan_f32, %res_nan_f32, FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  check.expect_eq_const %is_nan_f32, dense<true> : tensor<4xi1>

  return
}

// LOWER-LABEL: func.func @apply_hypot_f32(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
// LOWER-DAG:    %[[INF:.*]] = stablehlo.constant dense<0x7F800000> : tensor<4xf32>
// LOWER-DAG:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// LOWER-DAG:    %[[HI:.*]] = stablehlo.constant dense<9.22337203E+18> : tensor<4xf32>
// LOWER-DAG:    %[[LO:.*]] = stablehlo.constant dense<1.1920929E-7> : tensor<4xf32>
// LOWER-DAG:    %[[INVSCALE:.*]] = stablehlo.constant dense<1.29246971E-26> : tensor<4xf32>
// LOWER-DAG:    %[[SCALE:.*]] = stablehlo.constant dense<7.73712524E+25> : tensor<4xf32>
// LOWER-NOT:    stablehlo.divide
// LOWER:        %[[ABSX:.*]] = stablehlo.abs %arg0 : tensor<4xf32>
// LOWER-NEXT:   %[[ABSY:.*]] = stablehlo.abs %arg1 : tensor<4xf32>
// LOWER-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[ABSX]], %[[ABSY]] : tensor<4xf32>
// LOWER-NEXT:   %[[ISBIG:.*]] = stablehlo.compare GE, %[[MAX]], %[[HI]], FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// LOWER-NEXT:   %[[ISSMALL:.*]] = stablehlo.compare LE, %[[MAX]], %[[LO]], FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// LOWER-NEXT:   %[[S0:.*]] = stablehlo.select %[[ISSMALL]], %[[SCALE]], %[[ONE]] : tensor<4xi1>, tensor<4xf32>
// LOWER-NEXT:   %[[S:.*]] = stablehlo.select %[[ISBIG]], %[[INVSCALE]], %[[S0]] : tensor<4xi1>, tensor<4xf32>
// LOWER-NEXT:   %[[INVS0:.*]] = stablehlo.select %[[ISSMALL]], %[[INVSCALE]], %[[ONE]] : tensor<4xi1>, tensor<4xf32>
// LOWER-NEXT:   %[[INVS:.*]] = stablehlo.select %[[ISBIG]], %[[SCALE]], %[[INVS0]] : tensor<4xi1>, tensor<4xf32>
// LOWER-NEXT:   %[[SX:.*]] = stablehlo.multiply %[[ABSX]], %[[S]] : tensor<4xf32>
// LOWER-NEXT:   %[[SY:.*]] = stablehlo.multiply %[[ABSY]], %[[S]] : tensor<4xf32>
// LOWER-NEXT:   %[[SX2:.*]] = stablehlo.multiply %[[SX]], %[[SX]] : tensor<4xf32>
// LOWER-NEXT:   %[[SY2:.*]] = stablehlo.multiply %[[SY]], %[[SY]] : tensor<4xf32>
// LOWER-NEXT:   %[[SUMSQ:.*]] = stablehlo.add %[[SX2]], %[[SY2]] : tensor<4xf32>
// LOWER-NEXT:   %[[SQRT:.*]] = stablehlo.sqrt %[[SUMSQ]] : tensor<4xf32>
// LOWER-NEXT:   %[[SCALED:.*]] = stablehlo.multiply %[[SQRT]], %[[INVS]] : tensor<4xf32>
// LOWER-NEXT:   %[[XINF:.*]] = stablehlo.compare EQ, %[[ABSX]], %[[INF]], FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// LOWER-NEXT:   %[[YINF:.*]] = stablehlo.compare EQ, %[[ABSY]], %[[INF]], FLOAT : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// LOWER-NEXT:   %[[ISINF:.*]] = stablehlo.or %[[XINF]], %[[YINF]] : tensor<4xi1>
// LOWER-NEXT:   %[[RES:.*]] = stablehlo.select %[[ISINF]], %[[INF]], %[[SCALED]] : tensor<4xi1>, tensor<4xf32>
// LOWER-NEXT:   return %[[RES]] : tensor<4xf32>
// LOWER-NEXT: }

// LOWER-LABEL: func.func @apply_hypot_f64(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>) -> tensor<4xf64> {
// LOWER-DAG:    %[[INF:.*]] = stablehlo.constant dense<0x7FF0000000000000> : tensor<4xf64>
// LOWER-DAG:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf64>
// LOWER-DAG:    %[[HI:.*]] = stablehlo.constant dense<6.7039039649712985E+153> : tensor<4xf64>
// LOWER-DAG:    %[[LO:.*]] = stablehlo.constant dense<2.2204460492503131E-16> : tensor<4xf64>
// LOWER-DAG:    %[[INVSCALE:.*]] = stablehlo.constant dense<3.3121686421112381E-170> : tensor<4xf64>
// LOWER-DAG:    %[[SCALE:.*]] = stablehlo.constant dense<3.0191699398572331E+169> : tensor<4xf64>
// LOWER-NOT:    stablehlo.divide
// LOWER:        %[[ABSX:.*]] = stablehlo.abs %arg0 : tensor<4xf64>
// LOWER-NEXT:   %[[ABSY:.*]] = stablehlo.abs %arg1 : tensor<4xf64>
// LOWER-NEXT:   %[[MAX:.*]] = stablehlo.maximum %[[ABSX]], %[[ABSY]] : tensor<4xf64>
// LOWER-NEXT:   %[[ISBIG:.*]] = stablehlo.compare GE, %[[MAX]], %[[HI]], FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
// LOWER-NEXT:   %[[ISSMALL:.*]] = stablehlo.compare LE, %[[MAX]], %[[LO]], FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
// LOWER-NEXT:   %[[S0:.*]] = stablehlo.select %[[ISSMALL]], %[[SCALE]], %[[ONE]] : tensor<4xi1>, tensor<4xf64>
// LOWER-NEXT:   %[[S:.*]] = stablehlo.select %[[ISBIG]], %[[INVSCALE]], %[[S0]] : tensor<4xi1>, tensor<4xf64>
// LOWER-NEXT:   %[[INVS0:.*]] = stablehlo.select %[[ISSMALL]], %[[INVSCALE]], %[[ONE]] : tensor<4xi1>, tensor<4xf64>
// LOWER-NEXT:   %[[INVS:.*]] = stablehlo.select %[[ISBIG]], %[[SCALE]], %[[INVS0]] : tensor<4xi1>, tensor<4xf64>
// LOWER-NEXT:   %[[SX:.*]] = stablehlo.multiply %[[ABSX]], %[[S]] : tensor<4xf64>
// LOWER-NEXT:   %[[SY:.*]] = stablehlo.multiply %[[ABSY]], %[[S]] : tensor<4xf64>
// LOWER-NEXT:   %[[SX2:.*]] = stablehlo.multiply %[[SX]], %[[SX]] : tensor<4xf64>
// LOWER-NEXT:   %[[SY2:.*]] = stablehlo.multiply %[[SY]], %[[SY]] : tensor<4xf64>
// LOWER-NEXT:   %[[SUMSQ:.*]] = stablehlo.add %[[SX2]], %[[SY2]] : tensor<4xf64>
// LOWER-NEXT:   %[[SQRT:.*]] = stablehlo.sqrt %[[SUMSQ]] : tensor<4xf64>
// LOWER-NEXT:   %[[SCALED:.*]] = stablehlo.multiply %[[SQRT]], %[[INVS]] : tensor<4xf64>
// LOWER-NEXT:   %[[XINF:.*]] = stablehlo.compare EQ, %[[ABSX]], %[[INF]], FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
// LOWER-NEXT:   %[[YINF:.*]] = stablehlo.compare EQ, %[[ABSY]], %[[INF]], FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
// LOWER-NEXT:   %[[ISINF:.*]] = stablehlo.or %[[XINF]], %[[YINF]] : tensor<4xi1>
// LOWER-NEXT:   %[[RES:.*]] = stablehlo.select %[[ISINF]], %[[INF]], %[[SCALED]] : tensor<4xi1>, tensor<4xf64>
// LOWER-NEXT:   return %[[RES]] : tensor<4xf64>
// LOWER-NEXT: }

// LOWER-LABEL: func.func @apply_hypot_f16(%arg0: tensor<4xf16>, %arg1: tensor<4xf16>) -> tensor<4xf16> {
// LOWER-NOT:    enzymexla.math.hypot
// LOWER-NOT:    stablehlo.divide
// LOWER:        stablehlo.sqrt %{{.*}} : tensor<4xf16>
// LOWER:        stablehlo.or %{{.*}}, %{{.*}} : tensor<4xi1>
// LOWER:        return %{{.*}} : tensor<4xf16>
// LOWER-NEXT: }

// LOWER-LABEL: func.func @apply_hypot_bf16(%arg0: tensor<4xbf16>, %arg1: tensor<4xbf16>) -> tensor<4xbf16> {
// LOWER-NOT:    enzymexla.math.hypot
// LOWER-NOT:    stablehlo.divide
// LOWER:        stablehlo.sqrt %{{.*}} : tensor<4xbf16>
// LOWER:        stablehlo.or %{{.*}}, %{{.*}} : tensor<4xi1>
// LOWER:        return %{{.*}} : tensor<4xbf16>
// LOWER-NEXT: }

// f8E4M3FN has no infinity representation, so the +inf override is omitted.
// LOWER-LABEL: func.func @apply_hypot_f8(%arg0: tensor<4xf8E4M3FN>, %arg1: tensor<4xf8E4M3FN>) -> tensor<4xf8E4M3FN> {
// LOWER-NOT:    enzymexla.math.hypot
// LOWER-NOT:    stablehlo.divide
// LOWER:        %[[SQRT:.*]] = stablehlo.sqrt %{{.*}} : tensor<4xf8E4M3FN>
// LOWER-NEXT:   %[[RES:.*]] = stablehlo.multiply %[[SQRT]], %{{.*}} : tensor<4xf8E4M3FN>
// LOWER-NEXT:   return %[[RES]] : tensor<4xf8E4M3FN>
// LOWER-NEXT: }

// On TPU, f64 is emulated as double-float (f32 exponent range), so scale
// constants stay within f32 bounds (2^+-86) instead of 2^+-563.
// TPU-LABEL: func.func @apply_hypot_f64(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>) -> tensor<4xf64> {
// TPU-DAG:    stablehlo.constant dense<9.2233720368547758E+18> : tensor<4xf64>
// TPU-DAG:    stablehlo.constant dense<1.1920928955078125E-7> : tensor<4xf64>
// TPU-DAG:    stablehlo.constant dense<1.2924697071141057E-26> : tensor<4xf64>
// TPU-DAG:    stablehlo.constant dense<7.7371252455336267E+25> : tensor<4xf64>
// TPU:        stablehlo.sqrt %{{.*}} : tensor<4xf64>
// TPU:        return %{{.*}} : tensor<4xf64>
// TPU-NEXT: }
