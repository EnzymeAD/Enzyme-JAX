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
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    return %[[IOTA]] : tensor<8xi64>

// 2. 3D tiled linearization with an unchanged outer dim and inserted unit dims.
func.func @tiled_with_outer_and_unit_dims() -> tensor<3x1x24x1xi64> {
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
// CHECK-LABEL: func.func @tiled_with_outer_and_unit_dims() -> tensor<3x1x24x1xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 2 : tensor<3x1x24x1xi64>
// CHECK-NEXT:    return %[[IOTA]] : tensor<3x1x24x1xi64>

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
// CHECK-NEXT:    %[[C3:.+]] = stablehlo.constant dense<3> : tensor<8xi64>
// CHECK-NEXT:    %[[C2:.+]] = stablehlo.constant dense<2> : tensor<8xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[IOTA]], %[[C2]] : tensor<8xi64>
// CHECK-NEXT:    %[[ADD:.+]] = stablehlo.add %[[MUL]], %[[C3]] : tensor<8xi64>
// CHECK-NEXT:    return %[[ADD]] : tensor<8xi64>

// 4. Outer non-linearized dims merged alongside tiled collapse: 2x3x2x4 -> 6x8.
func.func @tiled_with_merged_outer_dims() -> tensor<6x8xi64> {
  %by = stablehlo.iota dim = 2 : tensor<2x3x2x4xi64>
  %ty = stablehlo.iota dim = 3 : tensor<2x3x2x4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<2x3x2x4xi64>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2x3x2x4xi64>
  %y = stablehlo.add %by4, %ty : tensor<2x3x2x4xi64>
  %res = stablehlo.reshape %y : (tensor<2x3x2x4xi64>) -> tensor<6x8xi64>
  return %res : tensor<6x8xi64>
}
// CHECK-LABEL: func.func @tiled_with_merged_outer_dims() -> tensor<6x8xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 1 : tensor<6x8xi64>
// CHECK-NEXT:    return %[[IOTA]] : tensor<6x8xi64>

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
// CHECK-NEXT:    %[[C7:.+]] = stablehlo.constant dense<7> : tensor<8xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    %[[SUB:.+]] = stablehlo.subtract %[[C7]], %[[IOTA]] : tensor<8xi64>
// CHECK-NEXT:    return %[[SUB]] : tensor<8xi64>

// 6. Negative test: mismatched stride (5*iota0 + iota1) is not contiguous.
func.func @no_fold_mismatched_stride() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xi64>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xi64>
  %c5 = stablehlo.constant dense<5> : tensor<2x4xi64>
  %by5 = stablehlo.multiply %by, %c5 : tensor<2x4xi64>
  %y2d = stablehlo.add %by5, %ty : tensor<2x4xi64>
  %y1d = stablehlo.reshape %y2d : (tensor<2x4xi64>) -> tensor<8xi64>
  return %y1d : tensor<8xi64>
}
// CHECK-LABEL: func.func @no_fold_mismatched_stride() -> tensor<8xi64>
// CHECK:         stablehlo.reshape

// 7. Linearization built from broadcasts of 1D expressions.
func.func @tiled_broadcast_terms() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 0 : tensor<2xi64>
  %ty = stablehlo.iota dim = 0 : tensor<4xi64>
  %c4 = stablehlo.constant dense<4> : tensor<2xi64>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2xi64>
  %by2d = stablehlo.broadcast_in_dim %by4, dims = [0] : (tensor<2xi64>) -> tensor<2x4xi64>
  %ty2d = stablehlo.broadcast_in_dim %ty, dims = [1] : (tensor<4xi64>) -> tensor<2x4xi64>
  %y2d = stablehlo.add %by2d, %ty2d : tensor<2x4xi64>
  %y1d = stablehlo.reshape %y2d : (tensor<2x4xi64>) -> tensor<8xi64>
  return %y1d : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_broadcast_terms() -> tensor<8xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    return %[[IOTA]] : tensor<8xi64>

// 8. Through transpose, shift_left, negate, and subtract.
func.func @tiled_transposed_shift_negate() -> tensor<8xi64> {
  %by = stablehlo.iota dim = 1 : tensor<4x2xi64>
  %ty = stablehlo.iota dim = 0 : tensor<4x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x2xi64>
  %by4 = stablehlo.shift_left %by, %c2 : tensor<4x2xi64>
  %nty = stablehlo.negate %ty : tensor<4x2xi64>
  %y = stablehlo.subtract %by4, %nty : tensor<4x2xi64>
  %yt = stablehlo.transpose %y, dims = [1, 0] : (tensor<4x2xi64>) -> tensor<2x4xi64>
  %y1d = stablehlo.reshape %yt : (tensor<2x4xi64>) -> tensor<8xi64>
  return %y1d : tensor<8xi64>
}
// CHECK-LABEL: func.func @tiled_transposed_shift_negate() -> tensor<8xi64>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xi64>
// CHECK-NEXT:    return %[[IOTA]] : tensor<8xi64>

// 9. Unsigned elements: 7 - (4*iota0 + iota1) -> 7 - iota0.
func.func @tiled_unsigned_negative_stride() -> tensor<8xui8> {
  %by = stablehlo.iota dim = 0 : tensor<2x4xui8>
  %ty = stablehlo.iota dim = 1 : tensor<2x4xui8>
  %c4 = stablehlo.constant dense<4> : tensor<2x4xui8>
  %c7 = stablehlo.constant dense<7> : tensor<2x4xui8>
  %by4 = stablehlo.multiply %by, %c4 : tensor<2x4xui8>
  %lin = stablehlo.add %by4, %ty : tensor<2x4xui8>
  %rev = stablehlo.subtract %c7, %lin : tensor<2x4xui8>
  %res = stablehlo.reshape %rev : (tensor<2x4xui8>) -> tensor<8xui8>
  return %res : tensor<8xui8>
}
// CHECK-LABEL: func.func @tiled_unsigned_negative_stride() -> tensor<8xui8>
// CHECK-NEXT:    %[[C7:.+]] = stablehlo.constant dense<7> : tensor<8xui8>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<8xui8>
// CHECK-NEXT:    %[[SUB:.+]] = stablehlo.subtract %[[C7]], %[[IOTA]] : tensor<8xui8>
// CHECK-NEXT:    return %[[SUB]] : tensor<8xui8>

// 10. Direct iota across a regrouping of trailing dimensions.
func.func @iota_regrouped_trailing_dims() -> tensor<2x3x2x2xf32> {
  %i = stablehlo.iota dim = 1 : tensor<2x3x4xf32>
  %res = stablehlo.reshape %i : (tensor<2x3x4xf32>) -> tensor<2x3x2x2xf32>
  return %res : tensor<2x3x2x2xf32>
}
// CHECK-LABEL: func.func @iota_regrouped_trailing_dims() -> tensor<2x3x2x2xf32>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 1 : tensor<2x3x2x2xf32>
// CHECK-NEXT:    return %[[IOTA]] : tensor<2x3x2x2xf32>

// 11. Unsigned ui8 can represent 0..199, so 100*iota0 + iota1 folds.
func.func @tiled_unsigned_extent_fits_ui8() -> tensor<200xui8> {
  %by = stablehlo.iota dim = 0 : tensor<2x100xui8>
  %ty = stablehlo.iota dim = 1 : tensor<2x100xui8>
  %c100 = stablehlo.constant dense<100> : tensor<2x100xui8>
  %by100 = stablehlo.multiply %by, %c100 : tensor<2x100xui8>
  %y2d = stablehlo.add %by100, %ty : tensor<2x100xui8>
  %y1d = stablehlo.reshape %y2d : (tensor<2x100xui8>) -> tensor<200xui8>
  return %y1d : tensor<200xui8>
}
// CHECK-LABEL: func.func @tiled_unsigned_extent_fits_ui8() -> tensor<200xui8>
// CHECK-NEXT:    %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<200xui8>
// CHECK-NEXT:    return %[[IOTA]] : tensor<200xui8>

// 12. Negative test: signed i8 cannot represent 0..199 without overflow.
func.func @no_fold_extent_exceeds_signed_i8() -> tensor<200xi8> {
  %by = stablehlo.iota dim = 0 : tensor<2x100xi8>
  %ty = stablehlo.iota dim = 1 : tensor<2x100xi8>
  %c100 = stablehlo.constant dense<100> : tensor<2x100xi8>
  %by100 = stablehlo.multiply %by, %c100 : tensor<2x100xi8>
  %y2d = stablehlo.add %by100, %ty : tensor<2x100xi8>
  %y1d = stablehlo.reshape %y2d : (tensor<2x100xi8>) -> tensor<200xi8>
  return %y1d : tensor<200xi8>
}
// CHECK-LABEL: func.func @no_fold_extent_exceeds_signed_i8() -> tensor<200xi8>
// CHECK:         stablehlo.reshape

// 13. Negative test: a dimension larger than 2^width must not hit APInt asserts.
func.func @no_fold_dim_exceeds_type() -> tensor<600xi8> {
  %by = stablehlo.iota dim = 0 : tensor<2x300xi8>
  %ty = stablehlo.iota dim = 1 : tensor<2x300xi8>
  %c44 = stablehlo.constant dense<44> : tensor<2x300xi8>
  %by44 = stablehlo.multiply %by, %c44 : tensor<2x300xi8>
  %y2d = stablehlo.add %by44, %ty : tensor<2x300xi8>
  %y1d = stablehlo.reshape %y2d : (tensor<2x300xi8>) -> tensor<600xi8>
  return %y1d : tensor<600xi8>
}
// CHECK-LABEL: func.func @no_fold_dim_exceeds_type() -> tensor<600xi8>
// CHECK:         stablehlo.reshape

// 14. Multi-axis tiled affine reshape with non-splat dense affine constants
// and cancelling cross-terms:
// 11 + 10*(2*j0 + j1) + (2*i0 + i1) : 2x2x2x2x2x1 -> 2x4x4x1.
func.func @tiled_multi_axis_dense_const_cancel() -> tensor<2x4x4x1xi64> {
  %c_pos = stablehlo.constant dense<[[0, 2], [4, 6]]> : tensor<2x2xi64>
  %c_neg = stablehlo.constant dense<[[0, -2], [-4, -6]]> : tensor<2x2xi64>
  %c_y = stablehlo.constant dense<[[10, 20], [30, 40]]> : tensor<2x2xi64>
  %c_x = stablehlo.constant dense<[[1, 2], [3, 4]]> : tensor<2x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<2x2x2x2xi64>

  %pos3 = stablehlo.broadcast_in_dim %c_pos, dims = [0, 1] : (tensor<2x2xi64>) -> tensor<2x2x2xi64>
  %i0 = stablehlo.iota dim = 2 : tensor<2x2x2xi64>
  %s0 = stablehlo.add %pos3, %i0 : tensor<2x2x2xi64>
  %s0b = stablehlo.broadcast_in_dim %s0, dims = [0, 1, 3] : (tensor<2x2x2xi64>) -> tensor<2x2x2x2xi64>
  %j1 = stablehlo.iota dim = 2 : tensor<2x2x2x2xi64>
  %s1 = stablehlo.subtract %s0b, %j1 : tensor<2x2x2x2xi64>
  %neg4 = stablehlo.broadcast_in_dim %c_neg, dims = [0, 1] : (tensor<2x2xi64>) -> tensor<2x2x2x2xi64>
  %s2 = stablehlo.add %neg4, %s1 : tensor<2x2x2x2xi64>
  %s3 = stablehlo.multiply %s2, %c2 : tensor<2x2x2x2xi64>
  %s3b = stablehlo.broadcast_in_dim %s3, dims = [0, 1, 2, 3] : (tensor<2x2x2x2xi64>) -> tensor<2x2x2x2x2x1xi64>
  %xb = stablehlo.broadcast_in_dim %c_x, dims = [2, 4] : (tensor<2x2xi64>) -> tensor<2x2x2x2x2x1xi64>
  %s4 = stablehlo.add %xb, %s3b : tensor<2x2x2x2x2x1xi64>
  %yb = stablehlo.broadcast_in_dim %c_y, dims = [1, 2] : (tensor<2x2xi64>) -> tensor<2x2x2x2x2x1xi64>
  %sum = stablehlo.add %yb, %s4 : tensor<2x2x2x2x2x1xi64>
  %res = stablehlo.reshape %sum : (tensor<2x2x2x2x2x1xi64>) -> tensor<2x4x4x1xi64>
  return %res : tensor<2x4x4x1xi64>
}
// CHECK-LABEL: func.func @tiled_multi_axis_dense_const_cancel() -> tensor<2x4x4x1xi64>
// CHECK-NOT:     stablehlo.reshape
// CHECK:         %[[C11:.+]] = stablehlo.constant dense<11> : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[C10:.+]] = stablehlo.constant dense<10> : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 1 : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[Y10:.+]] = stablehlo.multiply %[[Y]], %[[C10]] : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 2 : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[YX:.+]] = stablehlo.add %[[Y10]], %[[X]] : tensor<2x4x4x1xi64>
// CHECK-NEXT:    %[[RES:.+]] = stablehlo.add %[[YX]], %[[C11]] : tensor<2x4x4x1xi64>
// CHECK-NEXT:    return %[[RES]] : tensor<2x4x4x1xi64>

// 15. Cancellation to a pure constant folds directly to a splat.
func.func @tiled_cancels_to_constant() -> tensor<4xi64> {
  %c = stablehlo.constant dense<[[5, 6], [7, 8]]> : tensor<2x2xi64>
  %a = stablehlo.iota dim = 0 : tensor<2x2xi64>
  %b = stablehlo.iota dim = 1 : tensor<2x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<2x2xi64>
  %a2 = stablehlo.multiply %a, %c2 : tensor<2x2xi64>
  %lin = stablehlo.add %a2, %b : tensor<2x2xi64>
  %diff = stablehlo.subtract %c, %lin : tensor<2x2xi64>
  %res = stablehlo.reshape %diff : (tensor<2x2xi64>) -> tensor<4xi64>
  return %res : tensor<4xi64>
}
// CHECK-LABEL: func.func @tiled_cancels_to_constant() -> tensor<4xi64>
// CHECK-NEXT:    %[[C5:.+]] = stablehlo.constant dense<5> : tensor<4xi64>
// CHECK-NEXT:    return %[[C5]] : tensor<4xi64>

// 16. Negative test: non-affine dense constant must not fold.
func.func @no_fold_non_affine_dense_const() -> tensor<4xi64> {
  %c = stablehlo.constant dense<[[0, 1], [3, 7]]> : tensor<2x2xi64>
  %z = stablehlo.iota dim = 1 : tensor<2x2xi64>
  %s = stablehlo.add %c, %z : tensor<2x2xi64>
  %res = stablehlo.reshape %s : (tensor<2x2xi64>) -> tensor<4xi64>
  return %res : tensor<4xi64>
}
// CHECK-LABEL: func.func @no_fold_non_affine_dense_const() -> tensor<4xi64>
// CHECK:         stablehlo.reshape

// 17. Negative test: narrow-width non-splat dense constant with an extent
// larger than 2^width must not hit APInt assertions.
func.func @no_fold_narrow_dense_const_exceeds_type() -> tensor<10xi2> {
  %c = stablehlo.constant dense<[[0, 1, -2, -1, 0], [1, -2, -1, 0, 1]]> : tensor<2x5xi2>
  %a = stablehlo.iota dim = 0 : tensor<2x5xi2>
  %s = stablehlo.add %c, %a : tensor<2x5xi2>
  %res = stablehlo.reshape %s : (tensor<2x5xi2>) -> tensor<10xi2>
  return %res : tensor<10xi2>
}
// CHECK-LABEL: func.func @no_fold_narrow_dense_const_exceeds_type() -> tensor<10xi2>
// CHECK:         stablehlo.reshape

// 18. Negative test: multi-axis affine sum where no varying dimension is
// merged across the reshape must not be rewritten (keeps shared %sum).
func.func @no_fold_multi_axis_no_merge() -> (tensor<2x3x2x2xi64>, tensor<2x3x4xi64>) {
  %y = stablehlo.iota dim = 0 : tensor<2x3x2x2xi64>
  %x = stablehlo.iota dim = 1 : tensor<2x3x2x2xi64>
  %c3 = stablehlo.constant dense<3> : tensor<2x3x2x2xi64>
  %y3 = stablehlo.multiply %y, %c3 : tensor<2x3x2x2xi64>
  %sum = stablehlo.add %y3, %x : tensor<2x3x2x2xi64>
  %res = stablehlo.reshape %sum : (tensor<2x3x2x2xi64>) -> tensor<2x3x4xi64>
  return %sum, %res : tensor<2x3x2x2xi64>, tensor<2x3x4xi64>
}
// CHECK-LABEL: func.func @no_fold_multi_axis_no_merge()
// CHECK:         %[[SUM:.+]] = stablehlo.add
// CHECK:         %[[RES:.+]] = stablehlo.reshape %[[SUM]] : (tensor<2x3x2x2xi64>) -> tensor<2x3x4xi64>
// CHECK:         return %[[SUM]], %[[RES]]

func.func @main() {
  %r1 = func.call @tiled_2d_to_1d() : () -> tensor<8xi64>
  check.expect_eq_const %r1, dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>

  %r2 = func.call @tiled_with_outer_and_unit_dims() : () -> tensor<3x1x24x1xi64>
  %e2 = stablehlo.iota dim = 2 : tensor<3x1x24x1xi64>
  check.expect_eq %r2, %e2 : tensor<3x1x24x1xi64>

  %r3 = func.call @tiled_scaled_offset() : () -> tensor<8xi64>
  check.expect_eq_const %r3, dense<[3, 5, 7, 9, 11, 13, 15, 17]> : tensor<8xi64>

  %r4 = func.call @tiled_with_merged_outer_dims() : () -> tensor<6x8xi64>
  %e4 = stablehlo.iota dim = 1 : tensor<6x8xi64>
  check.expect_eq %r4, %e4 : tensor<6x8xi64>

  %r5 = func.call @tiled_negative_stride() : () -> tensor<8xi64>
  check.expect_eq_const %r5, dense<[7, 6, 5, 4, 3, 2, 1, 0]> : tensor<8xi64>

  %r6 = func.call @no_fold_mismatched_stride() : () -> tensor<8xi64>
  check.expect_eq_const %r6, dense<[0, 1, 2, 3, 5, 6, 7, 8]> : tensor<8xi64>

  %r7 = func.call @tiled_broadcast_terms() : () -> tensor<8xi64>
  check.expect_eq_const %r7, dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>

  %r8 = func.call @tiled_transposed_shift_negate() : () -> tensor<8xi64>
  check.expect_eq_const %r8, dense<[0, 1, 2, 3, 4, 5, 6, 7]> : tensor<8xi64>

  %r9 = func.call @tiled_unsigned_negative_stride() : () -> tensor<8xui8>
  check.expect_eq_const %r9, dense<[7, 6, 5, 4, 3, 2, 1, 0]> : tensor<8xui8>

  %r10 = func.call @iota_regrouped_trailing_dims() : () -> tensor<2x3x2x2xf32>
  %e10 = stablehlo.iota dim = 1 : tensor<2x3x2x2xf32>
  check.expect_eq %r10, %e10 : tensor<2x3x2x2xf32>

  %r11 = func.call @tiled_unsigned_extent_fits_ui8() : () -> tensor<200xui8>
  %e11 = stablehlo.iota dim = 0 : tensor<200xui8>
  check.expect_eq %r11, %e11 : tensor<200xui8>

  %r14 = func.call @tiled_multi_axis_dense_const_cancel() : () -> tensor<2x4x4x1xi64>
  %ey = stablehlo.iota dim = 1 : tensor<2x4x4x1xi64>
  %ex = stablehlo.iota dim = 2 : tensor<2x4x4x1xi64>
  %ec10 = stablehlo.constant dense<10> : tensor<2x4x4x1xi64>
  %ec11 = stablehlo.constant dense<11> : tensor<2x4x4x1xi64>
  %ey10 = stablehlo.multiply %ey, %ec10 : tensor<2x4x4x1xi64>
  %eyx = stablehlo.add %ey10, %ex : tensor<2x4x4x1xi64>
  %e14 = stablehlo.add %eyx, %ec11 : tensor<2x4x4x1xi64>
  check.expect_eq %r14, %e14 : tensor<2x4x4x1xi64>

  %r15 = func.call @tiled_cancels_to_constant() : () -> tensor<4xi64>
  check.expect_eq_const %r15, dense<5> : tensor<4xi64>

  %r16 = func.call @no_fold_non_affine_dense_const() : () -> tensor<4xi64>
  check.expect_eq_const %r16, dense<[0, 2, 3, 8]> : tensor<4xi64>

  %r17 = func.call @no_fold_narrow_dense_const_exceeds_type() : () -> tensor<10xi2>
  check.expect_eq_const %r17, dense<[0, 1, -2, -1, 0, -2, -1, 0, 1, -2]> : tensor<10xi2>

  %r18_sum, %r18_res = func.call @no_fold_multi_axis_no_merge() : () -> (tensor<2x3x2x2xi64>, tensor<2x3x4xi64>)
  %e18_sum = stablehlo.reshape %r18_sum : (tensor<2x3x2x2xi64>) -> tensor<2x3x4xi64>
  check.expect_eq %r18_res, %e18_sum : tensor<2x3x4xi64>
  return
}
