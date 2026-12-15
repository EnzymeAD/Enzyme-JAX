// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | stablehlo-translate --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// 1. Clamped iota gather via maximum/minimum: max(k - 1, 0) on a 3D tensor.
func.func @gather_clamped_minmax(%arg0: tensor<6x4x4xf32>) -> tensor<6x4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<6x4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<6x4x4x1xi64>
  %i = stablehlo.iota dim = 2 : tensor<6x4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6x4x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<6x4x4x1xi64>
  %km1 = stablehlo.subtract %k, %c1 : tensor<6x4x4x1xi64>
  %k_clamped = stablehlo.maximum %km1, %c0 : tensor<6x4x4x1xi64>
  %idx = stablehlo.concatenate %k_clamped, %j, %i, dim = 3 : (tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>) -> tensor<6x4x4x3xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      index_vector_dim = 3,
      start_index_map = [0, 1, 2]
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<6x4x4xf32>, tensor<6x4x4x3xi64>) -> tensor<6x4x4xf32>
  return %0 : tensor<6x4x4xf32>
}
// CHECK-LABEL: func.func @gather_clamped_minmax(%arg0: tensor<6x4x4xf32>) -> tensor<6x4x4xf32>
// CHECK-NEXT:    %[[S1:.*]] = stablehlo.slice %arg0 [0:5, 0:4, 0:4] : (tensor<6x4x4xf32>) -> tensor<5x4x4xf32>
// CHECK-NEXT:    %[[S0:.*]] = stablehlo.slice %arg0 [0:1, 0:4, 0:4] : (tensor<6x4x4xf32>) -> tensor<1x4x4xf32>
// CHECK-NEXT:    %[[CAT:.*]] = stablehlo.concatenate %[[S0]], %[[S1]], dim = 0 : (tensor<1x4x4xf32>, tensor<5x4x4xf32>) -> tensor<6x4x4xf32>
// CHECK-NEXT:    return %[[CAT]]

// 2. 3D gather with a non-splat clamped constant ramp [1, 2, 3, 4, 5, 5] along
// dim 0 and identity iotas along dims 1 and 2.
func.func @gather_clamped_const_ramp(%arg0: tensor<6x8x8xf32>) -> tensor<6x8x8xf32> {
  %k_ramp = stablehlo.constant dense<[1, 2, 3, 4, 5, 5]> : tensor<6xi64>
  %k = stablehlo.broadcast_in_dim %k_ramp, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8x1xi64>
  %y = stablehlo.iota dim = 1 : tensor<6x8x8x1xi64>
  %x = stablehlo.iota dim = 2 : tensor<6x8x8x1xi64>
  %idx = stablehlo.concatenate %k, %y, %x, dim = 3 : (tensor<6x8x8x1xi64>, tensor<6x8x8x1xi64>, tensor<6x8x8x1xi64>) -> tensor<6x8x8x3xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      index_vector_dim = 3,
      start_index_map = [0, 1, 2]
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> : (tensor<6x8x8xf32>, tensor<6x8x8x3xi64>) -> tensor<6x8x8xf32>
  return %0 : tensor<6x8x8xf32>
}
// CHECK-LABEL: func.func @gather_clamped_const_ramp(%arg0: tensor<6x8x8xf32>) -> tensor<6x8x8xf32>
// CHECK-NEXT:    %[[MID:.*]] = stablehlo.slice %arg0 [1:6, 0:8, 0:8] : (tensor<6x8x8xf32>) -> tensor<5x8x8xf32>
// CHECK-NEXT:    %[[HI:.*]] = stablehlo.slice %arg0 [5:6, 0:8, 0:8] : (tensor<6x8x8xf32>) -> tensor<1x8x8xf32>
// CHECK-NEXT:    %[[CAT:.*]] = stablehlo.concatenate %[[MID]], %[[HI]], dim = 0 : (tensor<5x8x8xf32>, tensor<1x8x8xf32>) -> tensor<6x8x8xf32>
// CHECK-NEXT:    return %[[CAT]]

// 3. Clamped gather with negative stride: min(max(4 - k, 1), 3) -> slice/concat + reverse.
func.func @gather_clamped_reverse(%arg0: tensor<5xf32>) -> tensor<5xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5x1xi64>
  %c4 = stablehlo.constant dense<4> : tensor<5x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<5x1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<5x1xi64>
  %rev = stablehlo.subtract %c4, %k : tensor<5x1xi64>
  %lo = stablehlo.maximum %rev, %c1 : tensor<5x1xi64>
  %clamped = stablehlo.minimum %lo, %c3 : tensor<5x1xi64>
  %0 = "stablehlo.gather"(%arg0, %clamped) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> : (tensor<5xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}
// CHECK-LABEL: func.func @gather_clamped_reverse
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.reverse

// 4. Scalar-bound stablehlo.clamp + non-unit stride + unindexed offset dim.
func.func @gather_scalar_clamp_strided_offset(%arg0: tensor<8x3xf32>) -> tensor<4x3xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %c2 = stablehlo.constant dense<2> : tensor<4x1xi64>
  %k2 = stablehlo.multiply %k, %c2 : tensor<4x1xi64>
  %lo = stablehlo.constant dense<1> : tensor<i64>
  %hi = stablehlo.constant dense<4> : tensor<i64>
  %clamped = stablehlo.clamp %lo, %k2, %hi : (tensor<i64>, tensor<4x1xi64>, tensor<i64>) -> tensor<4x1xi64>
  %0 = "stablehlo.gather"(%arg0, %clamped) <{
    dimension_numbers = #stablehlo.gather<
      offset_dims = [1],
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1, 3>
  }> : (tensor<8x3xf32>, tensor<4x1xi64>) -> tensor<4x3xf32>
  return %0 : tensor<4x3xf32>
}
// CHECK-LABEL: func.func @gather_scalar_clamp_strided_offset
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.concatenate

// 5. Single-element clamped endpoint ramp: [0, 2, 5, 8] = max(3*i - 1, 0).
func.func @gather_single_elem_clamped_ramp(%arg0: tensor<9xf32>) -> tensor<4xf32> {
  %idx = stablehlo.constant dense<[[0], [2], [5], [8]]> : tensor<4x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> : (tensor<9xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
// CHECK-LABEL: func.func @gather_single_elem_clamped_ramp
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.concatenate

// 6. Multi-axis simultaneous clamping: max(k - 1, 0) and min(j + 1, 3).
func.func @gather_2d_clamped(%arg0: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<4x4x1xi64>
  %c3 = stablehlo.constant dense<3> : tensor<4x4x1xi64>
  %km1 = stablehlo.subtract %k, %c1 : tensor<4x4x1xi64>
  %kc = stablehlo.maximum %km1, %c0 : tensor<4x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<4x4x1xi64>
  %jc = stablehlo.minimum %jp1, %c3 : tensor<4x4x1xi64>
  %idx = stablehlo.concatenate %kc, %jc, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> : (tensor<4x4xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %0 : tensor<4x4xf32>
}
// CHECK-LABEL: func.func @gather_2d_clamped
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.concatenate
// CHECK:         stablehlo.concatenate

// 7. Unsigned ui32 clamped indices: min(k + 1, 3) on tensor<4xf32>.
func.func @gather_ui32_clamped(%arg0: tensor<4xf32>) -> tensor<4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<4x1xui32>
  %c1 = stablehlo.constant dense<1> : tensor<4x1xui32>
  %c3 = stablehlo.constant dense<3> : tensor<4x1xui32>
  %kp1 = stablehlo.add %k, %c1 : tensor<4x1xui32>
  %clamped = stablehlo.minimum %kp1, %c3 : tensor<4x1xui32>
  %0 = "stablehlo.gather"(%arg0, %clamped) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf32>, tensor<4x1xui32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}
// CHECK-LABEL: func.func @gather_ui32_clamped
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.concatenate

// 8. Negative test: i8 wraparound (7 * 20 = 140 wraps to -116 -> max(-116, 0) = 0)
// must NOT be rewritten.
func.func @gather_i8_wrap_not_rewritten(%arg0: tensor<8xf32>) -> tensor<8xf32> {
  %k = stablehlo.iota dim = 0 : tensor<8x1xi8>
  %c20 = stablehlo.constant dense<20> : tensor<8x1xi8>
  %c0 = stablehlo.constant dense<0> : tensor<8x1xi8>
  %c7 = stablehlo.constant dense<7> : tensor<8x1xi8>
  %k20 = stablehlo.multiply %k, %c20 : tensor<8x1xi8>
  %lo = stablehlo.maximum %k20, %c0 : tensor<8x1xi8>
  %idx = stablehlo.minimum %lo, %c7 : tensor<8x1xi8>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> : (tensor<8xf32>, tensor<8x1xi8>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
// CHECK-LABEL: func.func @gather_i8_wrap_not_rewritten
// CHECK:         stablehlo.gather

// 9. Negative test: out-of-bounds clamped ramp is conservatively left alone.
func.func @gather_oob_not_rewritten(%arg0: tensor<4xf32>) -> tensor<5xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [4], [4]]> : tensor<5x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> : (tensor<4xf32>, tensor<5x1xi64>) -> tensor<5xf32>
  return %0 : tensor<5xf32>
}
// CHECK-LABEL: func.func @gather_oob_not_rewritten
// CHECK:         stablehlo.gather

func.func @main() {
  %x1d = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf32>
  %r_rev = func.call @gather_clamped_reverse(%x1d) : (tensor<5xf32>) -> tensor<5xf32>
  check.expect_eq_const %r_rev, dense<[40.0, 40.0, 30.0, 20.0, 20.0]> : tensor<5xf32>

  %x3d_i = stablehlo.iota dim = 0 : tensor<6x4x4xi64>
  %x3d = stablehlo.convert %x3d_i : (tensor<6x4x4xi64>) -> tensor<6x4x4xf32>
  %r_mm = func.call @gather_clamped_minmax(%x3d) : (tensor<6x4x4xf32>) -> tensor<6x4x4xf32>
  %exp_mm_k = stablehlo.constant dense<[0.0, 0.0, 1.0, 2.0, 3.0, 4.0]> : tensor<6xf32>
  %exp_mm = stablehlo.broadcast_in_dim %exp_mm_k, dims = [0] : (tensor<6xf32>) -> tensor<6x4x4xf32>
  check.expect_eq %r_mm, %exp_mm : tensor<6x4x4xf32>

  %g_k = stablehlo.iota dim = 0 : tensor<6x8x8xi64>
  %g_y = stablehlo.iota dim = 1 : tensor<6x8x8xi64>
  %g_x = stablehlo.iota dim = 2 : tensor<6x8x8xi64>
  %c100 = stablehlo.constant dense<100> : tensor<6x8x8xi64>
  %c10 = stablehlo.constant dense<10> : tensor<6x8x8xi64>
  %t0 = stablehlo.multiply %g_k, %c100 : tensor<6x8x8xi64>
  %t1 = stablehlo.multiply %g_y, %c10 : tensor<6x8x8xi64>
  %t2 = stablehlo.add %t0, %t1 : tensor<6x8x8xi64>
  %t3 = stablehlo.add %t2, %g_x : tensor<6x8x8xi64>
  %g3d = stablehlo.convert %t3 : (tensor<6x8x8xi64>) -> tensor<6x8x8xf32>
  %r_lin = func.call @gather_clamped_const_ramp(%g3d) : (tensor<6x8x8xf32>) -> tensor<6x8x8xf32>

  %exp_k1 = stablehlo.constant dense<[100, 200, 300, 400, 500, 500]> : tensor<6xi64>
  %exp_k3 = stablehlo.broadcast_in_dim %exp_k1, dims = [0] : (tensor<6xi64>) -> tensor<6x8x8xi64>
  %e1 = stablehlo.add %exp_k3, %t1 : tensor<6x8x8xi64>
  %e2 = stablehlo.add %e1, %g_x : tensor<6x8x8xi64>
  %exp_lin = stablehlo.convert %e2 : (tensor<6x8x8xi64>) -> tensor<6x8x8xf32>
  check.expect_eq %r_lin, %exp_lin : tensor<6x8x8xf32>

  %m_i = stablehlo.iota dim = 0 : tensor<8x3xi64>
  %m = stablehlo.convert %m_i : (tensor<8x3xi64>) -> tensor<8x3xf32>
  %r_off = func.call @gather_scalar_clamp_strided_offset(%m) : (tensor<8x3xf32>) -> tensor<4x3xf32>
  check.expect_eq_const %r_off, dense<[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0], [4.0, 4.0, 4.0]]> : tensor<4x3xf32>

  %x9_i = stablehlo.iota dim = 0 : tensor<9xi64>
  %x9 = stablehlo.convert %x9_i : (tensor<9xi64>) -> tensor<9xf32>
  %r_ramp = func.call @gather_single_elem_clamped_ramp(%x9) : (tensor<9xf32>) -> tensor<4xf32>
  check.expect_eq_const %r_ramp, dense<[0.0, 2.0, 5.0, 8.0]> : tensor<4xf32>

  %m4 = stablehlo.constant dense<[[0.0, 1.0, 2.0, 3.0],
                                  [10.0, 11.0, 12.0, 13.0],
                                  [20.0, 21.0, 22.0, 23.0],
                                  [30.0, 31.0, 32.0, 33.0]]> : tensor<4x4xf32>
  %r_2d = func.call @gather_2d_clamped(%m4) : (tensor<4x4xf32>) -> tensor<4x4xf32>
  check.expect_eq_const %r_2d, dense<[[1.0, 2.0, 3.0, 3.0],
                                      [1.0, 2.0, 3.0, 3.0],
                                      [11.0, 12.0, 13.0, 13.0],
                                      [21.0, 22.0, 23.0, 23.0]]> : tensor<4x4xf32>

  %x4 = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0]> : tensor<4xf32>
  %r_u32 = func.call @gather_ui32_clamped(%x4) : (tensor<4xf32>) -> tensor<4xf32>
  check.expect_eq_const %r_u32, dense<[20.0, 30.0, 40.0, 40.0]> : tensor<4xf32>

  %x8 = stablehlo.constant dense<[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]> : tensor<8xf32>
  %r_i8 = func.call @gather_i8_wrap_not_rewritten(%x8) : (tensor<8xf32>) -> tensor<8xf32>
  // k=7: (7*20) mod 256 as i8 = -116, clamped to [0, 7] -> 0.
  check.expect_eq_const %r_i8, dense<[0.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 0.0]> : tensor<8xf32>
  return
}
