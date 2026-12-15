// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. 2D tiled iota linearization collapsed to 1D: reshape(4*iota0 + iota1) -> iota0.
func.func @tiled_2d_to_1d() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xi64>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<2x4xi64>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2x4xi64>
  %y2d = stablehlo.add %by4, %ty : tensor<2x4xi64>
  %y1d = stablehlo.reshape %y2d : (tensor<2x4xi64>) -> tensor<8xi64>
  return %y1d : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_2d_to_1d() -> tensor<8xi64>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    return %0 : tensor<8xi64>

// 2. 3D tiled linearization with spectator outer dim and unit dims.
func.func @tiled_with_spectator_and_units() -> tensor<3x1x24x1xi64> {
  %a = stablehlo.iota dim = 1 : tensor<3x2x3x4xi64>
  %b = stablehlo.iota dim = 2 : tensor<3x2x3x4xi64>
  %c = stablehlo.iota dim = 3 : tensor<3x2x3x4xi64>
  %c12 = stablehlo.constant dense<12> : tensor<3x2x3x4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<3x2x3x4xi64>
  %a12 = stablehlo.multiply %a, %c12 : tensor<3x2x3x4xi64>
  %b4 = stablehlo.multiply %b, %c4 : tensor<3x2x3x4xi64>
  %ab = stablehlo.add %a12, %b4 : tensor<3x2x3x4xi64>
  %abc = stablehlo.add %ab, %c : tensor<3x2x3x4xi64>
  %res = stablehlo.reshape %abc : (tensor<3x2x3x4xi64>) -> tensor<3x1x24x1xi64>
  return %res : tensor<3x1x24x1xi64>
}
// CHECK-LABEL: func.func @tiled_with_spectator_and_units() -> tensor<3x1x24x1xi64>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 2 : tensor<3x1x24x1xi64>
// CHECK-NEXT:    return %0 : tensor<3x1x24x1xi64>

// 3. Scaled and offset tiled linearization: 2*(4*iota0 + iota1) + 3 -> 2*iota0 + 3.
func.func @tiled_scaled_offset() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xi64>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c8 = stablehlo.constant dense<8> : tensor<2x4xi64>
  %c2 = stablehlo.constant dense<2> : tensor<2x4xi64>
  %c3 = stablehlo.constant dense<3> : tensor<2x4xi64>
  %t0 = stablehlo.multiply %by, %c8 : tensor<2x4xi64>
  %t1 = stablehlo.multiply %ty, %c2 : tensor<2x4xi64>
  %sum = stablehlo.add %t0, %t1 : tensor<2x4xi64>
  %off = stablehlo.add %sum, %c3 : tensor<2x4xi64>
  %res = stablehlo.reshape %off : (tensor<2x4xi64>) -> tensor<8xi64>
  return %res : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_scaled_offset() -> tensor<8xi64>
// CHECK-NOT:     stablehlo.reshape
// CHECK:         stablehlo.iota dim = 0 : tensor<8xi64>

// 4. Spectator dims regrouped alongside tiled collapse: 2x3x2x4 -> 6x8.
func.func @tiled_with_merged_spectators() -> tensor<6x8xi64> {
  %by = stablehlo.iota dim = 2 : tensor<2x3x2x4xi64>
  %ty = stablehlo.iota dim = 3 : tensor<2x3x2x4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<2x3x2x4xi64>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2x3x2x4xi64>
  %y = stablehlo.add %by4, %ty : tensor<2x3x2x4xi64>
  %res = stablehlo.reshape %y : (tensor<2x3x2x4xi64>) -> tensor<6x8xi64>
  return %res : tensor<6x8xi64>
}
// CHECK-LABEL: func.func @tiled_with_merged_spectators() -> tensor<6x8xi64>
// CHECK-NEXT:    %0 = stablehlo.iota dim = 1 : tensor<6x8xi64>
// CHECK-NEXT:    return %0 : tensor<6x8xi64>

// 5. Negative stride tiled linearization: 7 - (4*iota0 + iota1) -> 7 - iota0.
func.func @tiled_negative_stride() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xi64>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<2x4xi64>
  %c7 = stablehlo.constant dense<7> : tensor<2x4xi64>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2x4xi64>
  %lin = stablehlo.add %by4, %ty : tensor<2x4xi64>
  %rev = stablehlo.subtract %c7, %lin : tensor<2x4xi64>
  %res = stablehlo.reshape %rev : (tensor<2x4xi64>) -> tensor<8xi64>
  return %res : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_negative_stride() -> tensor<8xi64>
// CHECK-NOT:     stablehlo.reshape
// CHECK:         stablehlo.iota dim = 0 : tensor<8xi64>

// 6. Negative test: mismatched stride (5*iota0 + iota1) is not contiguous.
func.func @tiled_mismatched_stride() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xi64>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<2x4xi64>
  %by5 = stablehlo.multiply %by, %c5 : tensor<2x4xi64>
  %y2d = stablehlo.add %by5, %ty : tensor<2x4xi64>
  %y1d = stablehlo.reshape %y2d : (tensor<2x4xi64>) -> tensor<8xi64>
  return %y1d : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_mismatched_stride() -> tensor<8xi64>
// CHECK:         stablehlo.reshape

func.func @main() {
  %r1 = func.call @tiled_2d_to_1d() : () -> tensor<8xi64>
  check.expect_eq_const %r1, dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>

  %r3 = func.call @tiled_scaled_offset() : () -> tensor<8xi64>
  check.expect_eq_const %r3, dense<[3, 5, 7, 9, 11, 13, 15, 17]> : tensor<8xi64>

  %r4 = func.call @tiled_mismatched_stride() : () -> tensor<8xi64>
  check.expect_eq_const %r4, dense<[0, 1, 2, 3, 5, 6, 7, 8]> : tensor<8xi64>

  %r5 = func.call @tiled_negative_stride() : () -> tensor<8xi64>
  check.expect_eq_const %r5, dense<[7, 6, 5, 4, 3, 2, 1, 0]> : tensor<8xi64>
  return
}
