// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=div_simplify;rem_simplify" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. 3D delinearization of k*64 + y*8 + x with a non-splat clamped constant
// ramp for k, recovering k, y, x without any divide or remainder ops.
func.func @delinearize_3d() -> (tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>) {
  %k_ramp = stablehlo.constant dense<[1, 2, 3, 4, 5, 5]> : tensor<6xi64>
  %k = stablehlo.broadcast_in_dim %k_ramp, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<6x8x8xi64>
  %x = stablehlo.iota dim = 2 : tensor<6x8x8xi64>
  %c64 = stablehlo.constant dense<64> : tensor<6x8x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<6x8x8xi64>
  %k64 = stablehlo.multiply %k, %c64 : tensor<6x8x8xi64>
  %y8 = stablehlo.multiply %y, %c8 : tensor<6x8x8xi64>
  %ky = stablehlo.add %k64, %y8 : tensor<6x8x8xi64>
  %lin = stablehlo.add %ky, %x : tensor<6x8x8xi64>

  %d0 = stablehlo.divide %lin, %c64 : tensor<6x8x8xi64>
  %r0 = stablehlo.remainder %lin, %c64 : tensor<6x8x8xi64>
  %d1 = stablehlo.divide %r0, %c8 : tensor<6x8x8xi64>
  %d2 = stablehlo.remainder %r0, %c8 : tensor<6x8x8xi64>
  return %d0, %d1, %d2 : tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>
}
// CHECK-LABEL: func.func @delinearize_3d()
// CHECK:         %[[K:.+]] = stablehlo.broadcast_in_dim
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 2
// CHECK-NEXT:    return %[[K]], %[[Y]], %[[X]]

// 2. Negative constant offset absorbed into positive remainder term:
// (8 * k + (clamp(y, 1, 5) - 1)) / 8 -> k, % 8 -> clamp(y, 1, 5) - 1.
func.func @shifted_clamped_rem() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x8xi64>
  %c5 = stablehlo.constant dense<5> : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %yc = stablehlo.clamp %c1, %y, %c5 : tensor<4x8xi64>
  %ym1 = stablehlo.subtract %yc, %c1 : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %lin = stablehlo.add %k8, %ym1 : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @shifted_clamped_rem()
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1>
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK:         %[[YC:.+]] = stablehlo.clamp
// CHECK-NEXT:    %[[R:.+]] = stablehlo.subtract %[[YC]], %[[C1]]
// CHECK-NEXT:    return %[[K]], %[[R]]

// 3. ShiftLeft multiple: ((k << 3) + y) / 8 -> k, % 8 -> y.
func.func @shl_multiple() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %k8 = stablehlo.shift_left %k, %c3 : tensor<4x8xi64>
  %lin = stablehlo.add %k8, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @shl_multiple()
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 4. Negative test: i8 wraparound in k * 16 (9 * 16 = 144 > 127) must NOT fold.
func.func @i8_wrap_kept() -> (tensor<10x4xi8>, tensor<10x4xi8>) {
  %k = stablehlo.iota dim = 0 : tensor<10x4xi8>
  %y = stablehlo.iota dim = 1 : tensor<10x4xi8>
  %c16 = stablehlo.constant dense<16> : tensor<10x4xi8>
  %k16 = stablehlo.multiply %k, %c16 : tensor<10x4xi8>
  %lin = stablehlo.add %k16, %y : tensor<10x4xi8>
  %q = stablehlo.divide %lin, %c16 : tensor<10x4xi8>
  %r = stablehlo.remainder %lin, %c16 : tensor<10x4xi8>
  return %q, %r : tensor<10x4xi8>, tensor<10x4xi8>
}
// CHECK-LABEL: func.func @i8_wrap_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 5. Negative test: remainder may reach divisor (y in [0, 8] >= 8) must NOT fold.
func.func @rem_overflow_kept() -> (tensor<4x9xi64>, tensor<4x9xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x9xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x9xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x9xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x9xi64>
  %lin = stablehlo.add %k8, %y : tensor<4x9xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x9xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x9xi64>
  return %q, %r : tensor<4x9xi64>, tensor<4x9xi64>
}
// CHECK-LABEL: func.func @rem_overflow_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 6. Unsigned ui32 delinearization.
func.func @unsigned_ui32() -> (tensor<4x8xui32>, tensor<4x8xui32>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xui32>
  %y = stablehlo.iota dim = 1 : tensor<4x8xui32>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xui32>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xui32>
  %lin = stablehlo.add %k8, %y : tensor<4x8xui32>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xui32>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xui32>
  return %q, %r : tensor<4x8xui32>, tensor<4x8xui32>
}
// CHECK-LABEL: func.func @unsigned_ui32()
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 7. Negative test: dividend may be negative ((8 * k + y - 10) / 8), where
// truncated division differs from Euclidean division; must NOT fold.
func.func @negative_dividend_kept() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %c10 = stablehlo.constant dense<10> : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %sum = stablehlo.add %k8, %y : tensor<4x8xi64>
  %lin = stablehlo.subtract %sum, %c10 : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @negative_dividend_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 8. Quotient coefficient other than one, and a constant carried into the
// quotient: (64 * k + 8 * y + x + 16) / 8 -> 8 * k + y + 2, % 8 -> x.
func.func @scaled_quotient() -> (tensor<4x8x8xi64>, tensor<4x8x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8x8xi64>
  %x = stablehlo.iota dim = 2 : tensor<4x8x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8x8xi64>
  %c16 = stablehlo.constant dense<16> : tensor<4x8x8xi64>
  %c64 = stablehlo.constant dense<64> : tensor<4x8x8xi64>
  %k64 = stablehlo.multiply %k, %c64 : tensor<4x8x8xi64>
  %y8 = stablehlo.multiply %y, %c8 : tensor<4x8x8xi64>
  %ky = stablehlo.add %k64, %y8 : tensor<4x8x8xi64>
  %kyx = stablehlo.add %ky, %x : tensor<4x8x8xi64>
  %lin = stablehlo.add %kyx, %c16 : tensor<4x8x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8x8xi64>
  return %q, %r : tensor<4x8x8xi64>, tensor<4x8x8xi64>
}
// CHECK-LABEL: func.func @scaled_quotient()
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2>
// CHECK-DAG:     %[[C8:.+]] = stablehlo.constant dense<8>
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 2
// CHECK-NEXT:    %[[K8:.+]] = stablehlo.multiply %[[K]], %[[C8]]
// CHECK-NEXT:    %[[KY:.+]] = stablehlo.add %[[K8]], %[[Y]]
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.add %[[KY]], %[[C2]]
// CHECK-NEXT:    return %[[Q]], %[[X]]

// 9. Negative quotient coefficient: (40 - 8 * k + y) / 8 -> 5 - k, % 8 -> y.
func.func @negative_scale() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %c40 = stablehlo.constant dense<40> : tensor<4x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xi64>
  %a = stablehlo.subtract %c40, %k8 : tensor<4x8xi64>
  %lin = stablehlo.add %a, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @negative_scale()
// CHECK:         %[[C5:.+]] = stablehlo.constant dense<5>
// CHECK-NEXT:    %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.subtract %[[C5]], %[[K]]
// CHECK-NEXT:    return %[[Q]], %[[Y]]

// 10. The quotient index is a clamped ramp built by concatenate.
func.func @concat_ramp() -> (tensor<6x8xi64>, tensor<6x8xi64>) {
  %ramp = stablehlo.iota dim = 0 : tensor<4xi64>
  %edge = stablehlo.constant dense<3> : tensor<2xi64>
  %k1 = stablehlo.concatenate %ramp, %edge, dim = 0 : (tensor<4xi64>, tensor<2xi64>) -> tensor<6xi64>
  %k = stablehlo.broadcast_in_dim %k1, dims = [0] : (tensor<6xi64>) -> tensor<6x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<6x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<6x8xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<6x8xi64>
  %lin = stablehlo.add %k8, %y : tensor<6x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<6x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<6x8xi64>
  return %q, %r : tensor<6x8xi64>, tensor<6x8xi64>
}
// CHECK-LABEL: func.func @concat_ramp()
// CHECK:         %[[K:.+]] = stablehlo.broadcast_in_dim
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 11. An intermediate sum may wrap as long as the whole sum is in range:
// ui32 ((y - 1) + 8 * k) + 1 wraps at y == 0, yet it is 8 * k + y.
func.func @wrapping_intermediate() -> (tensor<4x8xui32>, tensor<4x8xui32>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xui32>
  %y = stablehlo.iota dim = 1 : tensor<4x8xui32>
  %c1 = stablehlo.constant dense<1> : tensor<4x8xui32>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xui32>
  %ym1 = stablehlo.subtract %y, %c1 : tensor<4x8xui32>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x8xui32>
  %s = stablehlo.add %ym1, %k8 : tensor<4x8xui32>
  %lin = stablehlo.add %s, %c1 : tensor<4x8xui32>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xui32>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xui32>
  return %q, %r : tensor<4x8xui32>, tensor<4x8xui32>
}
// CHECK-LABEL: func.func @wrapping_intermediate()
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 12. A sum of twelve terms, deeper than the range analysis recurses: each
// leaf is bounded on its own. 64 * k + 11 * b with b in [0, 1].
func.func @long_sum() -> (tensor<4x2xi64>, tensor<4x2xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x2xi64>
  %b = stablehlo.iota dim = 1 : tensor<4x2xi64>
  %c64 = stablehlo.constant dense<64> : tensor<4x2xi64>
  %k64 = stablehlo.multiply %k, %c64 : tensor<4x2xi64>
  %s1 = stablehlo.add %k64, %b : tensor<4x2xi64>
  %s2 = stablehlo.add %s1, %b : tensor<4x2xi64>
  %s3 = stablehlo.add %s2, %b : tensor<4x2xi64>
  %s4 = stablehlo.add %s3, %b : tensor<4x2xi64>
  %s5 = stablehlo.add %s4, %b : tensor<4x2xi64>
  %s6 = stablehlo.add %s5, %b : tensor<4x2xi64>
  %s7 = stablehlo.add %s6, %b : tensor<4x2xi64>
  %s8 = stablehlo.add %s7, %b : tensor<4x2xi64>
  %s9 = stablehlo.add %s8, %b : tensor<4x2xi64>
  %s10 = stablehlo.add %s9, %b : tensor<4x2xi64>
  %lin = stablehlo.add %s10, %b : tensor<4x2xi64>
  %q = stablehlo.divide %lin, %c64 : tensor<4x2xi64>
  %r = stablehlo.remainder %lin, %c64 : tensor<4x2xi64>
  return %q, %r : tensor<4x2xi64>, tensor<4x2xi64>
}
// CHECK-LABEL: func.func @long_sum()
// CHECK-NEXT:    %[[C11:.+]] = stablehlo.constant dense<11>
// CHECK-NEXT:    %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[B:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[R:.+]] = stablehlo.multiply %[[B]], %[[C11]]
// CHECK-NEXT:    return %[[K]], %[[R]]

// 13. Unsigned ui64 values exceeding INT64_MAX: ((k << 62) + y) / 2^62 -> k,
// % 2^62 -> y (with k in [0, 3], max value 3 * 2^62 + 7 > INT64_MAX).
func.func @unsigned_ui64_high_bits() -> (tensor<4x8xui64>, tensor<4x8xui64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x8xui64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xui64>
  %c62 = stablehlo.constant dense<62> : tensor<4x8xui64>
  %div = stablehlo.constant dense<4611686018427387904> : tensor<4x8xui64>
  %k_shl = stablehlo.shift_left %k, %c62 : tensor<4x8xui64>
  %lin = stablehlo.add %k_shl, %y : tensor<4x8xui64>
  %q = stablehlo.divide %lin, %div : tensor<4x8xui64>
  %r = stablehlo.remainder %lin, %div : tensor<4x8xui64>
  return %q, %r : tensor<4x8xui64>, tensor<4x8xui64>
}
// CHECK-LABEL: func.func @unsigned_ui64_high_bits()
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 14. ShiftLeft in the remainder (not divisible by divisor): exercises
// getProvableIntegerRange(ShiftLeftOp) for (k * 8 + (y << 1)) / 8 -> k, % 8 -> y << 1.
func.func @shl_in_rem() -> (tensor<4x4xi64>, tensor<4x4xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4x4xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x4xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x4xi64>
  %k8 = stablehlo.multiply %k, %c8 : tensor<4x4xi64>
  %y2 = stablehlo.shift_left %y, %c1 : tensor<4x4xi64>
  %lin = stablehlo.add %k8, %y2 : tensor<4x4xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x4xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x4xi64>
  return %q, %r : tensor<4x4xi64>, tensor<4x4xi64>
}
// CHECK-LABEL: func.func @shl_in_rem()
// CHECK:         %[[C1:.+]] = stablehlo.constant dense<1>
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK:         %[[Y2:.+]] = stablehlo.shift_left %[[Y]], %[[C1]]
// CHECK-NEXT:    return %[[K]], %[[Y2]]

// 15. Negative test: ShiftLeft overflowing signed i8 (2 << 6 = -128) in the
// remainder must fall back to full type range and NOT fold.
func.func @shl_overflow_in_rem_kept() -> (tensor<2x3xi8>, tensor<2x3xi8>) {
  %k = stablehlo.iota dim = 0 : tensor<2x3xi8>
  %y = stablehlo.iota dim = 1 : tensor<2x3xi8>
  %c6 = stablehlo.constant dense<6> : tensor<2x3xi8>
  %c65 = stablehlo.constant dense<65> : tensor<2x3xi8>
  %k65 = stablehlo.multiply %k, %c65 : tensor<2x3xi8>
  %y64 = stablehlo.shift_left %y, %c6 : tensor<2x3xi8>
  %lin = stablehlo.add %k65, %y64 : tensor<2x3xi8>
  %q = stablehlo.divide %lin, %c65 : tensor<2x3xi8>
  %r = stablehlo.remainder %lin, %c65 : tensor<2x3xi8>
  return %q, %r : tensor<2x3xi8>, tensor<2x3xi8>
}
// CHECK-LABEL: func.func @shl_overflow_in_rem_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 16. A constant under a broadcast whose elements are all multiples, with
// lin = broadcast([64, 64, 128, 192]) + 8 * y + x + 10:
// lin / 64 -> broadcast([1, 1, 2, 3]), (lin / 8) % 8 -> y + 1, lin % 8 -> x + 2.
func.func @bcast_dense_const_multiple() -> (tensor<4x4x4xi64>, tensor<4x4x4xi64>, tensor<4x4x4xi64>) {
  %k_scaled = stablehlo.constant dense<[64, 64, 128, 192]> : tensor<4xi64>
  %kb = stablehlo.broadcast_in_dim %k_scaled, dims = [0] : (tensor<4xi64>) -> tensor<4x4x4xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x4x4xi64>
  %x = stablehlo.iota dim = 2 : tensor<4x4x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x4x4xi64>
  %c10 = stablehlo.constant dense<10> : tensor<4x4x4xi64>
  %c64 = stablehlo.constant dense<64> : tensor<4x4x4xi64>
  %y8 = stablehlo.multiply %y, %c8 : tensor<4x4x4xi64>
  %s0 = stablehlo.add %kb, %y8 : tensor<4x4x4xi64>
  %s1 = stablehlo.add %s0, %x : tensor<4x4x4xi64>
  %lin = stablehlo.add %s1, %c10 : tensor<4x4x4xi64>

  %d0 = stablehlo.divide %lin, %c64 : tensor<4x4x4xi64>
  %t1 = stablehlo.divide %lin, %c8 : tensor<4x4x4xi64>
  %d1 = stablehlo.remainder %t1, %c8 : tensor<4x4x4xi64>
  %d2 = stablehlo.remainder %lin, %c8 : tensor<4x4x4xi64>
  return %d0, %d1, %d2 : tensor<4x4x4xi64>, tensor<4x4x4xi64>, tensor<4x4x4xi64>
}
// CHECK-LABEL: func.func @bcast_dense_const_multiple()
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<4x4x4xi64>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<4x4x4xi64>
// CHECK-DAG:     %[[K:.+]] = stablehlo.constant dense<[1, 1, 2, 3]> : tensor<4xi64>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 2
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0]
// CHECK-NEXT:    %[[D1:.+]] = stablehlo.add %[[Y]], %[[C1]]
// CHECK-NEXT:    %[[D2:.+]] = stablehlo.add %[[X]], %[[C2]]
// CHECK-NEXT:    return %[[KB]], %[[D1]], %[[D2]]

// 17. Negative test: an element of the constant is not a multiple.
func.func @bcast_dense_const_indivisible_kept() -> (tensor<3x4xi64>, tensor<3x4xi64>) {
  %k_bad = stablehlo.constant dense<[8, 9, 16]> : tensor<3xi64>
  %kb = stablehlo.broadcast_in_dim %k_bad, dims = [0] : (tensor<3xi64>) -> tensor<3x4xi64>
  %y = stablehlo.iota dim = 1 : tensor<3x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<3x4xi64>
  %lin = stablehlo.add %kb, %y : tensor<3x4xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<3x4xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<3x4xi64>
  return %q, %r : tensor<3x4xi64>, tensor<3x4xi64>
}
// CHECK-LABEL: func.func @bcast_dense_const_indivisible_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 18. A scalar constant under a broadcast:
// (broadcast(24) + y) / 8 -> broadcast(3), % 8 -> y.
func.func @bcast_rank0_const_multiple() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %c24 = stablehlo.constant dense<24> : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %c24, dims = [] : (tensor<i64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_rank0_const_multiple()
// CHECK:         %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[C3]], dims = []
// CHECK-NEXT:    return %[[KB]], %[[Y]]

// 19. An unsigned constant with elements above the signed maximum:
// (broadcast([128, 192]) + y) / 64 -> broadcast([2, 3]), % 64 -> y.
func.func @bcast_dense_const_ui8() -> (tensor<2x4xui8>, tensor<2x4xui8>) {
  %k_scaled = stablehlo.constant dense<[128, 192]> : tensor<2xui8>
  %kb = stablehlo.broadcast_in_dim %k_scaled, dims = [0] : (tensor<2xui8>) -> tensor<2x4xui8>
  %y = stablehlo.iota dim = 1 : tensor<2x4xui8>
  %c64 = stablehlo.constant dense<64> : tensor<2x4xui8>
  %lin = stablehlo.add %kb, %y : tensor<2x4xui8>
  %q = stablehlo.divide %lin, %c64 : tensor<2x4xui8>
  %r = stablehlo.remainder %lin, %c64 : tensor<2x4xui8>
  return %q, %r : tensor<2x4xui8>, tensor<2x4xui8>
}
// CHECK-LABEL: func.func @bcast_dense_const_ui8()
// CHECK:         %[[K:.+]] = stablehlo.constant dense<[2, 3]> : tensor<2xui8>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0]
// CHECK-NEXT:    return %[[KB]], %[[Y]]

// 20. A signed constant with negative elements:
// (broadcast([-128, -64]) + 64 + 64 + y) / 64 -> broadcast([-2, -1]) + 2, % 64 -> y.
func.func @bcast_dense_const_signed_negative_i8() -> (tensor<2x4xi8>, tensor<2x4xi8>) {
  %k_scaled = stablehlo.constant dense<[-128, -64]> : tensor<2xi8>
  %kb = stablehlo.broadcast_in_dim %k_scaled, dims = [0] : (tensor<2xi8>) -> tensor<2x4xi8>
  %y = stablehlo.iota dim = 1 : tensor<2x4xi8>
  %c64 = stablehlo.constant dense<64> : tensor<2x4xi8>
  %s0 = stablehlo.add %kb, %c64 : tensor<2x4xi8>
  %s1 = stablehlo.add %s0, %c64 : tensor<2x4xi8>
  %lin = stablehlo.add %s1, %y : tensor<2x4xi8>
  %q = stablehlo.divide %lin, %c64 : tensor<2x4xi8>
  %r = stablehlo.remainder %lin, %c64 : tensor<2x4xi8>
  return %q, %r : tensor<2x4xi8>, tensor<2x4xi8>
}
// CHECK-LABEL: func.func @bcast_dense_const_signed_negative_i8()
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<2x4xi8>
// CHECK-DAG:     %[[K:.+]] = stablehlo.constant dense<[-2, -1]> : tensor<2xi8>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0]
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.add %[[KB]], %[[C2]]
// CHECK-NEXT:    return %[[Q]], %[[Y]]

// 21. A constant that is not under a broadcast:
// ([[8, 8, 8, 8], [16, 16, 16, 16]] + y) / 8 -> [[1, 1, 1, 1], [2, 2, 2, 2]], % 8 -> y.
func.func @dense_const_multiple() -> (tensor<2x4xi64>, tensor<2x4xi64>) {
  %k_scaled = stablehlo.constant dense<[[8, 8, 8, 8], [16, 16, 16, 16]]> : tensor<2x4xi64>
  %y = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<2x4xi64>
  %lin = stablehlo.add %k_scaled, %y : tensor<2x4xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<2x4xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<2x4xi64>
  return %q, %r : tensor<2x4xi64>, tensor<2x4xi64>
}
// CHECK-LABEL: func.func @dense_const_multiple()
// CHECK:         %[[K:.+]] = stablehlo.constant dense<{{\[\[}}1, 1, 1, 1], [2, 2, 2, 2]]> : tensor<2x4xi64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK-NEXT:    return %[[K]], %[[Y]]

// 22. The same broadcast constant appearing both scaled by divisor and directly:
// (kb * 8 + kb + y) / 8 -> kb + broadcast([1, 2]), % 8 -> y.
func.func @bcast_const_scaled_and_direct() -> (tensor<2x4xi64>, tensor<2x4xi64>) {
  %k_scaled = stablehlo.constant dense<[8, 16]> : tensor<2xi64>
  %kb = stablehlo.broadcast_in_dim %k_scaled, dims = [0] : (tensor<2xi64>) -> tensor<2x4xi64>
  %y = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<2x4xi64>
  %kb8 = stablehlo.multiply %kb, %c8 : tensor<2x4xi64>
  %s0 = stablehlo.add %kb8, %kb : tensor<2x4xi64>
  %lin = stablehlo.add %s0, %y : tensor<2x4xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<2x4xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<2x4xi64>
  return %q, %r : tensor<2x4xi64>, tensor<2x4xi64>
}
// CHECK-LABEL: func.func @bcast_const_scaled_and_direct()
// CHECK-DAG:     %[[K8:.+]] = stablehlo.constant dense<[8, 16]> : tensor<2xi64>
// CHECK-DAG:     %[[K1:.+]] = stablehlo.constant dense<[1, 2]> : tensor<2xi64>
// CHECK:         %[[KB8:.+]] = stablehlo.broadcast_in_dim %[[K8]], dims = [0]
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK:         %[[KB1:.+]] = stablehlo.broadcast_in_dim %[[K1]], dims = [0]
// CHECK:         %[[Q:.+]] = stablehlo.add %[[KB8]], %[[KB1]]
// CHECK:         return %[[Q]], %[[Y]]

// 23. Broadcast of a non-constant multiply by a multiple of the divisor:
// (broadcast((max(iota, 1) + 2) * 64) + 8 * y + x) / 64 -> broadcast(max(iota, 1) + 2),
// (lin / 8) % 8 -> y, lin % 8 -> x.
func.func @bcast_mul_multiple() -> (tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>) {
  %ik = stablehlo.iota dim = 0 : tensor<6xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6xi64>
  %c2 = stablehlo.constant dense<2> : tensor<6xi64>
  %c64_1d = stablehlo.constant dense<64> : tensor<6xi64>
  %k0 = stablehlo.maximum %ik, %c1 : tensor<6xi64>
  %k = stablehlo.add %k0, %c2 : tensor<6xi64>
  %k64_1d = stablehlo.multiply %k, %c64_1d : tensor<6xi64>
  %k64 = stablehlo.broadcast_in_dim %k64_1d, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<6x8x8xi64>
  %x = stablehlo.iota dim = 2 : tensor<6x8x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<6x8x8xi64>
  %c64 = stablehlo.constant dense<64> : tensor<6x8x8xi64>
  %y8 = stablehlo.multiply %y, %c8 : tensor<6x8x8xi64>
  %s0 = stablehlo.add %k64, %y8 : tensor<6x8x8xi64>
  %lin = stablehlo.add %s0, %x : tensor<6x8x8xi64>

  %d0 = stablehlo.divide %lin, %c64 : tensor<6x8x8xi64>
  %t1 = stablehlo.divide %lin, %c8 : tensor<6x8x8xi64>
  %d1 = stablehlo.remainder %t1, %c8 : tensor<6x8x8xi64>
  %d2 = stablehlo.remainder %lin, %c8 : tensor<6x8x8xi64>
  return %d0, %d1, %d2 : tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>
}
// CHECK-LABEL: func.func @bcast_mul_multiple()
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K:.+]] = stablehlo.add %{{.+}}, %{{.+}} : tensor<6xi64>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1
// CHECK:         %[[X:.+]] = stablehlo.iota dim = 2
// CHECK:         %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
// CHECK:         return %[[KB]], %[[Y]], %[[X]]

// 24. Broadcast of a shift_left by a multiple of a power-of-two divisor:
// (broadcast(k << 3) + y) / 8 -> broadcast(k), % 8 -> y.
func.func @bcast_shl_multiple() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4xi64>
  %k8_1d = stablehlo.shift_left %k, %c3 : tensor<4xi64>
  %k8 = stablehlo.broadcast_in_dim %k8_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %k8, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_shl_multiple()
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x8xi64>
// CHECK:         %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK:         return %[[KB]], %[[Y]]

// 25. Combining like broadcast-multiply quotient terms:
// (broadcast(k * 16) - broadcast(k * 8) + y) / 8 -> broadcast(k), % 8 -> y.
func.func @bcast_mul_combine_terms() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c8_1d = stablehlo.constant dense<8> : tensor<4xi64>
  %c16_1d = stablehlo.constant dense<16> : tensor<4xi64>
  %k8_1d = stablehlo.multiply %k, %c8_1d : tensor<4xi64>
  %k16_1d = stablehlo.multiply %k, %c16_1d : tensor<4xi64>
  %k8 = stablehlo.broadcast_in_dim %k8_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %k16 = stablehlo.broadcast_in_dim %k16_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %diff = stablehlo.subtract %k16, %k8 : tensor<4x8xi64>
  %lin = stablehlo.add %diff, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_mul_combine_terms()
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x8xi64>
// CHECK:         %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK:         return %[[KB]], %[[Y]]

// 26. The same multiple broadcast along different dimensions gives distinct
// quotient terms:
// (broadcast(k * 8, [0]) + broadcast(k * 8, [1]) + 3) / 8
//   -> broadcast(k, [0]) + broadcast(k, [1]), % 8 -> 3.
func.func @bcast_mul_distinct_dims() -> (tensor<4x4xi64>, tensor<4x4xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c8_1d = stablehlo.constant dense<8> : tensor<4xi64>
  %k8_1d = stablehlo.multiply %k, %c8_1d : tensor<4xi64>
  %k8_0 = stablehlo.broadcast_in_dim %k8_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x4xi64>
  %k8_1 = stablehlo.broadcast_in_dim %k8_1d, dims = [1] : (tensor<4xi64>) -> tensor<4x4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x4xi64>
  %sum = stablehlo.add %k8_0, %k8_1 : tensor<4x4xi64>
  %lin = stablehlo.add %sum, %c3 : tensor<4x4xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x4xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x4xi64>
  return %q, %r : tensor<4x4xi64>, tensor<4x4xi64>
}
// CHECK-LABEL: func.func @bcast_mul_distinct_dims()
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[C3:.+]] = stablehlo.constant dense<3> : tensor<4x4xi64>
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK:         %[[K0:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] : (tensor<4xi64>) -> tensor<4x4xi64>
// CHECK:         %[[K1:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [1] : (tensor<4xi64>) -> tensor<4x4xi64>
// CHECK:         %[[Q:.+]] = stablehlo.add %[[K0]], %[[K1]]
// CHECK:         return %[[Q]], %[[C3]]

// 27. Negative test: i8 wraparound under broadcast(k * 16) must NOT fold.
func.func @bcast_mul_i8_wrap_kept() -> (tensor<10x4xi8>, tensor<10x4xi8>) {
  %k = stablehlo.iota dim = 0 : tensor<10xi8>
  %c16_1d = stablehlo.constant dense<16> : tensor<10xi8>
  %k16_1d = stablehlo.multiply %k, %c16_1d : tensor<10xi8>
  %k16 = stablehlo.broadcast_in_dim %k16_1d, dims = [0] : (tensor<10xi8>) -> tensor<10x4xi8>
  %y = stablehlo.iota dim = 1 : tensor<10x4xi8>
  %c16 = stablehlo.constant dense<16> : tensor<10x4xi8>
  %lin = stablehlo.add %k16, %y : tensor<10x4xi8>
  %q = stablehlo.divide %lin, %c16 : tensor<10x4xi8>
  %r = stablehlo.remainder %lin, %c16 : tensor<10x4xi8>
  return %q, %r : tensor<10x4xi8>, tensor<10x4xi8>
}
// CHECK-LABEL: func.func @bcast_mul_i8_wrap_kept()
// CHECK:         stablehlo.divide
// CHECK:         stablehlo.remainder

// 28. End-to-end invariant-dim broadcast + delinearization + clamped gather
// verified by the StableHLO interpreter under max_constant_expansion=1.
func.func @invariant_bcast_delinearized_gather(%arg0: tensor<8x10x12xf32>) -> (tensor<4x6x8xf32>, tensor<4x6x8xf32>) {
  %c12 = stablehlo.constant dense<12> : tensor<4x6x8x1xi64>
  %c10 = stablehlo.constant dense<10> : tensor<4x6x8x1xi64>
  %c120 = stablehlo.constant dense<120> : tensor<4x6x8x1xi64>
  %c120_2d = stablehlo.constant dense<120> : tensor<4x3xi64>
  %c1_2d = stablehlo.constant dense<1> : tensor<4x3xi64>
  %c2_2d = stablehlo.constant dense<2> : tensor<4x3xi64>
  %c4_2d = stablehlo.constant dense<4> : tensor<4x3xi64>
  %c25 = stablehlo.constant dense<25> : tensor<4x6x8x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x6x8x1xi64>

  %ik = stablehlo.iota dim = 0 : tensor<4x3xi64>
  %iy = stablehlo.iota dim = 1 : tensor<4x6x8x1xi64>
  %ix = stablehlo.iota dim = 2 : tensor<4x6x8x1xi64>
  %y12 = stablehlo.multiply %iy, %c12 : tensor<4x6x8x1xi64>
  %yx = stablehlo.add %y12, %ix : tensor<4x6x8x1xi64>
  %yx_off = stablehlo.add %yx, %c25 : tensor<4x6x8x1xi64>

  // Lower clamp: max(ik, 1) + 1 -> [2, 2, 3, 4], y + 2, x + 2.
  %lo = stablehlo.maximum %ik, %c1_2d : tensor<4x3xi64>
  %ka = stablehlo.add %lo, %c1_2d : tensor<4x3xi64>
  %ka_mul = stablehlo.multiply %ka, %c120_2d : tensor<4x3xi64>
  %ka_bcast = stablehlo.broadcast_in_dim %ka_mul, dims = [0, 1] : (tensor<4x3xi64>) -> tensor<4x3x2x4x2x1xi64>
  %ka_4d = stablehlo.reshape %ka_bcast : (tensor<4x3x2x4x2x1xi64>) -> tensor<4x6x8x1xi64>
  %lin_a0 = stablehlo.add %ka_4d, %yx_off : tensor<4x6x8x1xi64>
  %lin_a = stablehlo.add %lin_a0, %c1 : tensor<4x6x8x1xi64>
  %az = stablehlo.divide %lin_a, %c120 : tensor<4x6x8x1xi64>
  %ay0 = stablehlo.divide %lin_a, %c12 : tensor<4x6x8x1xi64>
  %ay = stablehlo.remainder %ay0, %c10 : tensor<4x6x8x1xi64>
  %ax = stablehlo.remainder %lin_a, %c12 : tensor<4x6x8x1xi64>
  %idx_a = stablehlo.concatenate %az, %ay, %ax, dim = 3 : (tensor<4x6x8x1xi64>, tensor<4x6x8x1xi64>, tensor<4x6x8x1xi64>) -> tensor<4x6x8x3xi64>
  %ga = "stablehlo.gather"(%arg0, %idx_a) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      start_index_map = [0, 1, 2],
      index_vector_dim = 3
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<8x10x12xf32>, tensor<4x6x8x3xi64>) -> tensor<4x6x8xf32>

  // Upper clamp: min(ik + 2, 4) + 1 -> [3, 4, 5, 5], y + 2, x + 2.
  %kb0 = stablehlo.add %ik, %c2_2d : tensor<4x3xi64>
  %hi = stablehlo.minimum %kb0, %c4_2d : tensor<4x3xi64>
  %kb = stablehlo.add %hi, %c1_2d : tensor<4x3xi64>
  %kb_mul = stablehlo.multiply %kb, %c120_2d : tensor<4x3xi64>
  %kb_bcast = stablehlo.broadcast_in_dim %kb_mul, dims = [0, 1] : (tensor<4x3xi64>) -> tensor<4x3x2x4x2x1xi64>
  %kb_4d = stablehlo.reshape %kb_bcast : (tensor<4x3x2x4x2x1xi64>) -> tensor<4x6x8x1xi64>
  %lin_b0 = stablehlo.add %kb_4d, %yx_off : tensor<4x6x8x1xi64>
  %lin_b = stablehlo.add %lin_b0, %c1 : tensor<4x6x8x1xi64>
  %bz = stablehlo.divide %lin_b, %c120 : tensor<4x6x8x1xi64>
  %by0 = stablehlo.divide %lin_b, %c12 : tensor<4x6x8x1xi64>
  %by = stablehlo.remainder %by0, %c10 : tensor<4x6x8x1xi64>
  %bx = stablehlo.remainder %lin_b, %c12 : tensor<4x6x8x1xi64>
  %idx_b = stablehlo.concatenate %bz, %by, %bx, dim = 3 : (tensor<4x6x8x1xi64>, tensor<4x6x8x1xi64>, tensor<4x6x8x1xi64>) -> tensor<4x6x8x3xi64>
  %gb = "stablehlo.gather"(%arg0, %idx_b) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      start_index_map = [0, 1, 2],
      index_vector_dim = 3
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<8x10x12xf32>, tensor<4x6x8x3xi64>) -> tensor<4x6x8xf32>
  return %ga, %gb : tensor<4x6x8xf32>, tensor<4x6x8xf32>
}

func.func @main() {
  %d0, %d1, %d2 = func.call @delinearize_3d() : () -> (tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>)
  %exp_k1 = stablehlo.constant dense<[1, 2, 3, 4, 5, 5]> : tensor<6xi64>
  %exp_k = stablehlo.broadcast_in_dim %exp_k1, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
  %exp_y = stablehlo.iota dim = 1 : tensor<6x8x8xi64>
  %exp_x = stablehlo.iota dim = 2 : tensor<6x8x8xi64>
  check.expect_eq %d0, %exp_k : tensor<6x8x8xi64>
  check.expect_eq %d1, %exp_y : tensor<6x8x8xi64>
  check.expect_eq %d2, %exp_x : tensor<6x8x8xi64>

  %sq, %sr = func.call @shifted_clamped_rem() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  %exp_sq = stablehlo.iota dim = 0 : tensor<4x8xi64>
  %exp_sr1 = stablehlo.constant dense<[0, 0, 1, 2, 3, 4, 4, 4]> : tensor<8xi64>
  %exp_sr = stablehlo.broadcast_in_dim %exp_sr1, dims = [1] : (tensor<8xi64>) -> tensor<4x8xi64>
  check.expect_eq %sq, %exp_sq : tensor<4x8xi64>
  check.expect_eq %sr, %exp_sr : tensor<4x8xi64>

  %uq, %ur = func.call @unsigned_ui32() : () -> (tensor<4x8xui32>, tensor<4x8xui32>)
  %exp_uq = stablehlo.iota dim = 0 : tensor<4x8xui32>
  %exp_ur = stablehlo.iota dim = 1 : tensor<4x8xui32>
  check.expect_eq %uq, %exp_uq : tensor<4x8xui32>
  check.expect_eq %ur, %exp_ur : tensor<4x8xui32>

  %wq, %wr = func.call @i8_wrap_kept() : () -> (tensor<10x4xi8>, tensor<10x4xi8>)
  %wq_slice = stablehlo.slice %wq [9:10, 0:1] : (tensor<10x4xi8>) -> tensor<1x1xi8>
  // 9 * 16 = 144 wraps in i8 to -112; -112 / 16 = -7 (not 9).
  check.expect_eq_const %wq_slice, dense<[[-7]]> : tensor<1x1xi8>

  %hq, %hr = func.call @shl_multiple() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq %hq, %exp_sq : tensor<4x8xi64>
  %exp_hr = stablehlo.iota dim = 1 : tensor<4x8xi64>
  check.expect_eq %hr, %exp_hr : tensor<4x8xi64>

  // 8 * k + y + 2 and x.
  %cq, %cr = func.call @scaled_quotient() : () -> (tensor<4x8x8xi64>, tensor<4x8x8xi64>)
  %exp_ck = stablehlo.iota dim = 0 : tensor<4x8x8xi64>
  %exp_cy = stablehlo.iota dim = 1 : tensor<4x8x8xi64>
  %exp_c8 = stablehlo.constant dense<8> : tensor<4x8x8xi64>
  %exp_c2 = stablehlo.constant dense<2> : tensor<4x8x8xi64>
  %exp_ck8 = stablehlo.multiply %exp_ck, %exp_c8 : tensor<4x8x8xi64>
  %exp_cky = stablehlo.add %exp_ck8, %exp_cy : tensor<4x8x8xi64>
  %exp_cq = stablehlo.add %exp_cky, %exp_c2 : tensor<4x8x8xi64>
  %exp_cr = stablehlo.iota dim = 2 : tensor<4x8x8xi64>
  check.expect_eq %cq, %exp_cq : tensor<4x8x8xi64>
  check.expect_eq %cr, %exp_cr : tensor<4x8x8xi64>

  // 5 - k and y.
  %nq, %nr = func.call @negative_scale() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  %exp_n5 = stablehlo.constant dense<5> : tensor<4x8xi64>
  %exp_nq = stablehlo.subtract %exp_n5, %exp_sq : tensor<4x8xi64>
  check.expect_eq %nq, %exp_nq : tensor<4x8xi64>
  check.expect_eq %nr, %exp_hr : tensor<4x8xi64>

  %rq, %rr = func.call @concat_ramp() : () -> (tensor<6x8xi64>, tensor<6x8xi64>)
  %exp_rq1 = stablehlo.constant dense<[0, 1, 2, 3, 3, 3]> : tensor<6xi64>
  %exp_rq = stablehlo.broadcast_in_dim %exp_rq1, dims = [0] : (tensor<6xi64>) -> tensor<6x8xi64>
  %exp_rr = stablehlo.iota dim = 1 : tensor<6x8xi64>
  check.expect_eq %rq, %exp_rq : tensor<6x8xi64>
  check.expect_eq %rr, %exp_rr : tensor<6x8xi64>

  %iq, %ir = func.call @wrapping_intermediate() : () -> (tensor<4x8xui32>, tensor<4x8xui32>)
  check.expect_eq %iq, %exp_uq : tensor<4x8xui32>
  check.expect_eq %ir, %exp_ur : tensor<4x8xui32>

  // k and 11 * b.
  %lq, %lr = func.call @long_sum() : () -> (tensor<4x2xi64>, tensor<4x2xi64>)
  %exp_lq = stablehlo.iota dim = 0 : tensor<4x2xi64>
  %exp_lb = stablehlo.iota dim = 1 : tensor<4x2xi64>
  %exp_l11 = stablehlo.constant dense<11> : tensor<4x2xi64>
  %exp_lr = stablehlo.multiply %exp_lb, %exp_l11 : tensor<4x2xi64>
  check.expect_eq %lq, %exp_lq : tensor<4x2xi64>
  check.expect_eq %lr, %exp_lr : tensor<4x2xi64>

  %u64q, %u64r = func.call @unsigned_ui64_high_bits() : () -> (tensor<4x8xui64>, tensor<4x8xui64>)
  %exp_u64q = stablehlo.iota dim = 0 : tensor<4x8xui64>
  %exp_u64r = stablehlo.iota dim = 1 : tensor<4x8xui64>
  check.expect_eq %u64q, %exp_u64q : tensor<4x8xui64>
  check.expect_eq %u64r, %exp_u64r : tensor<4x8xui64>

  %srq, %srr = func.call @shl_in_rem() : () -> (tensor<4x4xi64>, tensor<4x4xi64>)
  %exp_srq = stablehlo.iota dim = 0 : tensor<4x4xi64>
  %exp_sry = stablehlo.iota dim = 1 : tensor<4x4xi64>
  %exp_c1 = stablehlo.constant dense<1> : tensor<4x4xi64>
  %exp_srr = stablehlo.shift_left %exp_sry, %exp_c1 : tensor<4x4xi64>
  check.expect_eq %srq, %exp_srq : tensor<4x4xi64>
  check.expect_eq %srr, %exp_srr : tensor<4x4xi64>

  %soq, %sor = func.call @shl_overflow_in_rem_kept() : () -> (tensor<2x3xi8>, tensor<2x3xi8>)
  %soq_slice = stablehlo.slice %soq [0:1, 2:3] : (tensor<2x3xi8>) -> tensor<1x1xi8>
  // 2 << 6 wraps in i8 to -128; -128 / 65 = -1 (not 0).
  check.expect_eq_const %soq_slice, dense<[[-1]]> : tensor<1x1xi8>

  %bc0, %bc1, %bc2 = func.call @bcast_dense_const_multiple() : () -> (tensor<4x4x4xi64>, tensor<4x4x4xi64>, tensor<4x4x4xi64>)
  %exp_bc0_1d = stablehlo.constant dense<[1, 1, 2, 3]> : tensor<4xi64>
  %exp_bc0 = stablehlo.broadcast_in_dim %exp_bc0_1d, dims = [0] : (tensor<4xi64>) -> tensor<4x4x4xi64>
  %exp_bc_y = stablehlo.iota dim = 1 : tensor<4x4x4xi64>
  %exp_bc_x = stablehlo.iota dim = 2 : tensor<4x4x4xi64>
  %exp_bc_c1 = stablehlo.constant dense<1> : tensor<4x4x4xi64>
  %exp_bc_c2 = stablehlo.constant dense<2> : tensor<4x4x4xi64>
  %exp_bc1 = stablehlo.add %exp_bc_y, %exp_bc_c1 : tensor<4x4x4xi64>
  %exp_bc2 = stablehlo.add %exp_bc_x, %exp_bc_c2 : tensor<4x4x4xi64>
  check.expect_eq %bc0, %exp_bc0 : tensor<4x4x4xi64>
  check.expect_eq %bc1, %exp_bc1 : tensor<4x4x4xi64>
  check.expect_eq %bc2, %exp_bc2 : tensor<4x4x4xi64>

  %biq, %bir = func.call @bcast_dense_const_indivisible_kept() : () -> (tensor<3x4xi64>, tensor<3x4xi64>)
  %bir_slice = stablehlo.slice %bir [1:2, 0:1] : (tensor<3x4xi64>) -> tensor<1x1xi64>
  check.expect_eq_const %bir_slice, dense<[[1]]> : tensor<1x1xi64>

  %r0cq, %r0cr = func.call @bcast_rank0_const_multiple() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq_const %r0cq, dense<3> : tensor<4x8xi64>
  check.expect_eq %r0cr, %exp_hr : tensor<4x8xi64>

  %u8q, %u8r = func.call @bcast_dense_const_ui8() : () -> (tensor<2x4xui8>, tensor<2x4xui8>)
  %exp_u8q_1d = stablehlo.constant dense<[2, 3]> : tensor<2xui8>
  %exp_u8q = stablehlo.broadcast_in_dim %exp_u8q_1d, dims = [0] : (tensor<2xui8>) -> tensor<2x4xui8>
  %exp_u8r = stablehlo.iota dim = 1 : tensor<2x4xui8>
  check.expect_eq %u8q, %exp_u8q : tensor<2x4xui8>
  check.expect_eq %u8r, %exp_u8r : tensor<2x4xui8>

  %s8q, %s8r = func.call @bcast_dense_const_signed_negative_i8() : () -> (tensor<2x4xi8>, tensor<2x4xi8>)
  %exp_s8q = stablehlo.iota dim = 0 : tensor<2x4xi8>
  %exp_s8r = stablehlo.iota dim = 1 : tensor<2x4xi8>
  check.expect_eq %s8q, %exp_s8q : tensor<2x4xi8>
  check.expect_eq %s8r, %exp_s8r : tensor<2x4xi8>

  %dq, %dr = func.call @dense_const_multiple() : () -> (tensor<2x4xi64>, tensor<2x4xi64>)
  check.expect_eq_const %dq, dense<[[1, 1, 1, 1], [2, 2, 2, 2]]> : tensor<2x4xi64>
  %exp_dr = stablehlo.iota dim = 1 : tensor<2x4xi64>
  check.expect_eq %dr, %exp_dr : tensor<2x4xi64>

  %sdq, %sdr = func.call @bcast_const_scaled_and_direct() : () -> (tensor<2x4xi64>, tensor<2x4xi64>)
  check.expect_eq_const %sdq, dense<[[9, 9, 9, 9], [18, 18, 18, 18]]> : tensor<2x4xi64>
  check.expect_eq %sdr, %exp_dr : tensor<2x4xi64>

  %bm0, %bm1, %bm2 = func.call @bcast_mul_multiple() : () -> (tensor<6x8x8xi64>, tensor<6x8x8xi64>, tensor<6x8x8xi64>)
  %exp_bm0_1d = stablehlo.constant dense<[3, 3, 4, 5, 6, 7]> : tensor<6xi64>
  %exp_bm0 = stablehlo.broadcast_in_dim %exp_bm0_1d, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
  check.expect_eq %bm0, %exp_bm0 : tensor<6x8x8xi64>
  check.expect_eq %bm1, %exp_y : tensor<6x8x8xi64>
  check.expect_eq %bm2, %exp_x : tensor<6x8x8xi64>

  %bsq, %bsr = func.call @bcast_shl_multiple() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq %bsq, %exp_sq : tensor<4x8xi64>
  check.expect_eq %bsr, %exp_hr : tensor<4x8xi64>

  %bcq, %bcr = func.call @bcast_mul_combine_terms() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq %bcq, %exp_sq : tensor<4x8xi64>
  check.expect_eq %bcr, %exp_hr : tensor<4x8xi64>

  %bdq, %bdr = func.call @bcast_mul_distinct_dims() : () -> (tensor<4x4xi64>, tensor<4x4xi64>)
  check.expect_eq_const %bdq, dense<[[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6]]> : tensor<4x4xi64>
  check.expect_eq_const %bdr, dense<3> : tensor<4x4xi64>

  %bwq, %bwr = func.call @bcast_mul_i8_wrap_kept() : () -> (tensor<10x4xi8>, tensor<10x4xi8>)
  %bwq_slice = stablehlo.slice %bwq [9:10, 0:1] : (tensor<10x4xi8>) -> tensor<1x1xi8>
  check.expect_eq_const %bwq_slice, dense<[[-7]]> : tensor<1x1xi8>

  %flat = stablehlo.iota dim = 0 : tensor<960xf32>
  %grid = stablehlo.reshape %flat : (tensor<960xf32>) -> tensor<8x10x12xf32>
  %ga, %gb = func.call @invariant_bcast_delinearized_gather(%grid) : (tensor<8x10x12xf32>) -> (tensor<4x6x8xf32>, tensor<4x6x8xf32>)
  %exp_ga_body = stablehlo.slice %grid [2:5, 2:8, 2:10] : (tensor<8x10x12xf32>) -> tensor<3x6x8xf32>
  %exp_ga_edge = stablehlo.slice %grid [2:3, 2:8, 2:10] : (tensor<8x10x12xf32>) -> tensor<1x6x8xf32>
  %exp_ga = stablehlo.concatenate %exp_ga_edge, %exp_ga_body, dim = 0 : (tensor<1x6x8xf32>, tensor<3x6x8xf32>) -> tensor<4x6x8xf32>
  %exp_gb_body = stablehlo.slice %grid [3:6, 2:8, 2:10] : (tensor<8x10x12xf32>) -> tensor<3x6x8xf32>
  %exp_gb_edge = stablehlo.slice %grid [5:6, 2:8, 2:10] : (tensor<8x10x12xf32>) -> tensor<1x6x8xf32>
  %exp_gb = stablehlo.concatenate %exp_gb_body, %exp_gb_edge, dim = 0 : (tensor<3x6x8xf32>, tensor<1x6x8xf32>) -> tensor<4x6x8xf32>
  check.expect_eq %ga, %exp_ga : tensor<4x6x8xf32>
  check.expect_eq %gb, %exp_gb : tensor<4x6x8xf32>
  return
}
