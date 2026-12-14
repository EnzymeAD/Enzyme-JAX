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

// 16. Broadcast non-splat dense constant multiple:
// (broadcast([64, 64, 128, 192]) + 8 * y + x + 10) / 64 and / 8, % 8.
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
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-DAG:     %[[K1:.+]] = stablehlo.constant dense<[1, 1, 2, 3]> : tensor<4xi64>
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<4x4x4xi64>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<4x4x4xi64>
// CHECK-DAG:     %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x4x4xi64>
// CHECK-DAG:     %[[X:.+]] = stablehlo.iota dim = 2 : tensor<4x4x4xi64>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-DAG:     %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K1]], dims = [0] : (tensor<4xi64>) -> tensor<4x4x4xi64>
// CHECK-DAG:     %[[D1:.+]] = stablehlo.add %[[Y]], %[[C1]] : tensor<4x4x4xi64>
// CHECK-DAG:     %[[D2:.+]] = stablehlo.add %[[X]], %[[C2]] : tensor<4x4x4xi64>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         return %[[KB]], %[[D1]], %[[D2]] : tensor<4x4x4xi64>, tensor<4x4x4xi64>, tensor<4x4x4xi64>

// 17. Broadcast-wrapped multiply multiple:
// (broadcast(k * 16) + y) / 16 -> broadcast(k), % 16 -> y.
func.func @bcast_mul_multiple() -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %k = stablehlo.iota dim = 0 : tensor<4xi64>
  %c16_1d = stablehlo.constant dense<16> : tensor<4xi64>
  %k16 = stablehlo.multiply %k, %c16_1d : tensor<4xi64>
  %kb = stablehlo.broadcast_in_dim %k16, dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c16 = stablehlo.constant dense<16> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c16 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c16 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_mul_multiple()
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x8xi64>
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [0] : (tensor<4xi64>) -> tensor<4x8xi64>
// CHECK-NEXT:    return %[[KB]], %[[Y]]

// 18. Negative test: dense constant not divisible by divisor must NOT fold.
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

// 19. Rank-0 broadcast_in_dim wrapping multiply:
// (broadcast(clamp(k, 0, 3) * 8, dims=[]) + y) / 8 -> broadcast(clamp(k, 0, 3), dims=[]), % 8 -> y.
func.func @bcast_rank0_mul_multiple(%k_in: tensor<i64>) -> (tensor<4x8xi64>, tensor<4x8xi64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %c8_0d = stablehlo.constant dense<8> : tensor<i64>
  %k = stablehlo.clamp %c0, %k_in, %c3 : tensor<i64>
  %k8 = stablehlo.multiply %k, %c8_0d : tensor<i64>
  %kb = stablehlo.broadcast_in_dim %k8, dims = [] : (tensor<i64>) -> tensor<4x8xi64>
  %y = stablehlo.iota dim = 1 : tensor<4x8xi64>
  %c8 = stablehlo.constant dense<8> : tensor<4x8xi64>
  %lin = stablehlo.add %kb, %y : tensor<4x8xi64>
  %q = stablehlo.divide %lin, %c8 : tensor<4x8xi64>
  %r = stablehlo.remainder %lin, %c8 : tensor<4x8xi64>
  return %q, %r : tensor<4x8xi64>, tensor<4x8xi64>
}
// CHECK-LABEL: func.func @bcast_rank0_mul_multiple(
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K:.+]] = stablehlo.clamp
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x8xi64>
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K]], dims = [] : (tensor<i64>) -> tensor<4x8xi64>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-NEXT:    return %[[KB]], %[[Y]] : tensor<4x8xi64>, tensor<4x8xi64>

// 20. Rank-0 broadcast_in_dim wrapping a scalar constant:
// (broadcast(dense<24> : tensor<i64>, dims=[]) + y) / 8 -> broadcast(dense<3>, dims=[]), % 8 -> y.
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
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<4x8xi64>
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[C3]], dims = [] : (tensor<i64>) -> tensor<4x8xi64>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-NEXT:    return %[[KB]], %[[Y]] : tensor<4x8xi64>, tensor<4x8xi64>

// 21. Unsigned ui8 non-splat dense constant multiple with high bit set:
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
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[K1:.+]] = stablehlo.constant dense<[2, 3]> : tensor<2xui8>
// CHECK:         %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<2x4xui8>
// CHECK-NEXT:    %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K1]], dims = [0] : (tensor<2xui8>) -> tensor<2x4xui8>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-NEXT:    return %[[KB]], %[[Y]] : tensor<2x4xui8>, tensor<2x4xui8>

// 22. Negative signed i8 non-splat dense constant multiple:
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
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-DAG:     %[[K1:.+]] = stablehlo.constant dense<[-2, -1]> : tensor<2xi8>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<2x4xi8>
// CHECK-DAG:     %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<2x4xi8>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK:         %[[KB:.+]] = stablehlo.broadcast_in_dim %[[K1]], dims = [0] : (tensor<2xi8>) -> tensor<2x4xi8>
// CHECK-NEXT:    %[[Q:.+]] = stablehlo.add %[[KB]], %[[C2]] : tensor<2x4xi8>
// CHECK-NOT:     stablehlo.divide
// CHECK-NOT:     stablehlo.remainder
// CHECK-NEXT:    return %[[Q]], %[[Y]] : tensor<2x4xi8>, tensor<2x4xi8>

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

  %bmq, %bmr = func.call @bcast_mul_multiple() : () -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq %bmq, %exp_sq : tensor<4x8xi64>
  check.expect_eq %bmr, %exp_hr : tensor<4x8xi64>

  %biq, %bir = func.call @bcast_dense_const_indivisible_kept() : () -> (tensor<3x4xi64>, tensor<3x4xi64>)
  %bir_slice = stablehlo.slice %bir [1:2, 0:1] : (tensor<3x4xi64>) -> tensor<1x1xi64>
  check.expect_eq_const %bir_slice, dense<[[1]]> : tensor<1x1xi64>

  %r0_in = stablehlo.constant dense<2> : tensor<i64>
  %r0mq, %r0mr = func.call @bcast_rank0_mul_multiple(%r0_in) : (tensor<i64>) -> (tensor<4x8xi64>, tensor<4x8xi64>)
  check.expect_eq_const %r0mq, dense<2> : tensor<4x8xi64>
  check.expect_eq %r0mr, %exp_hr : tensor<4x8xi64>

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
  return
}
