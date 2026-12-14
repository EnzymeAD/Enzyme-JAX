// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt="enable_auto_batching_passes=true" --canonicalize --cse | FileCheck %s

// Reproducer for Reactant.jl#3932: four stores per iteration into one vector
// at disjoint affine offsets i, i + n, i + 2n, i + 3n (including Reactant's
// 1-based loop + scalar_index_to_cartesian remainder).
func.func @offsets_complex(%arg0: tensor<4096xcomplex<f64>>) -> tensor<16384xcomplex<f64>> {
  %c0_i64 = stablehlo.constant dense<0> : tensor<i64>
  %c1_i64 = stablehlo.constant dense<1> : tensor<i64>
  %c4096_i64 = stablehlo.constant dense<4096> : tensor<i64>
  %c8192_i64 = stablehlo.constant dense<8192> : tensor<i64>
  %c12288_i64 = stablehlo.constant dense<12288> : tensor<i64>
  %c16384_i64 = stablehlo.constant dense<16384> : tensor<i64>
  %c1_i32 = stablehlo.constant dense<1> : tensor<i32>
  %cst0 = stablehlo.constant dense<(0.000000e+00,0.000000e+00)> : tensor<16384xcomplex<f64>>
  %c2f = stablehlo.constant dense<2.000000e+00> : tensor<f64>
  %c3f = stablehlo.constant dense<3.000000e+00> : tensor<f64>
  %c4f = stablehlo.constant dense<4.000000e+00> : tensor<f64>
  %0:2 = stablehlo.while(%counter = %c0_i64, %out = %cst0) : tensor<i64>, tensor<16384xcomplex<f64>>
  cond {
    %cond = stablehlo.compare LT, %counter, %c4096_i64 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %i = stablehlo.add %c1_i64, %counter : tensor<i64>
    %next = stablehlo.add %counter, %c1_i64 : tensor<i64>

    %a_sub = stablehlo.subtract %i, %c1_i64 : tensor<i64>
    %a_rem = stablehlo.remainder %a_sub, %c4096_i64 : tensor<i64>
    %a_add = stablehlo.add %a_rem, %c1_i64 : tensor<i64>
    %a_i32 = stablehlo.convert %a_add : (tensor<i64>) -> tensor<i32>
    %a_idx = stablehlo.subtract %a_i32, %c1_i32 : tensor<i32>
    %ai = stablehlo.dynamic_slice %arg0, %a_idx, sizes = [1] : (tensor<4096xcomplex<f64>>, tensor<i32>) -> tensor<1xcomplex<f64>>
    %ais = stablehlo.reshape %ai : (tensor<1xcomplex<f64>>) -> tensor<complex<f64>>
    %re = stablehlo.real %ais : (tensor<complex<f64>>) -> tensor<f64>
    %im = stablehlo.imag %ais : (tensor<complex<f64>>) -> tensor<f64>

    %o1_rem = stablehlo.remainder %a_sub, %c16384_i64 : tensor<i64>
    %o1_add = stablehlo.add %o1_rem, %c1_i64 : tensor<i64>
    %o1_i32 = stablehlo.convert %o1_add : (tensor<i64>) -> tensor<i32>
    %o1_idx = stablehlo.subtract %o1_i32, %c1_i32 : tensor<i32>
    %v1 = stablehlo.reshape %ais : (tensor<complex<f64>>) -> tensor<1xcomplex<f64>>
    %d1 = stablehlo.dynamic_update_slice %out, %v1, %o1_idx : (tensor<16384xcomplex<f64>>, tensor<1xcomplex<f64>>, tensor<i32>) -> tensor<16384xcomplex<f64>>

    %re2 = stablehlo.multiply %re, %c2f : tensor<f64>
    %im2 = stablehlo.multiply %im, %c2f : tensor<f64>
    %z2 = stablehlo.complex %re2, %im2 : tensor<complex<f64>>
    %v2 = stablehlo.reshape %z2 : (tensor<complex<f64>>) -> tensor<1xcomplex<f64>>
    %i_n = stablehlo.add %i, %c4096_i64 : tensor<i64>
    %o2_sub = stablehlo.subtract %i_n, %c1_i64 : tensor<i64>
    %o2_rem = stablehlo.remainder %o2_sub, %c16384_i64 : tensor<i64>
    %o2_add = stablehlo.add %o2_rem, %c1_i64 : tensor<i64>
    %o2_i32 = stablehlo.convert %o2_add : (tensor<i64>) -> tensor<i32>
    %o2_idx = stablehlo.subtract %o2_i32, %c1_i32 : tensor<i32>
    %d2 = stablehlo.dynamic_update_slice %d1, %v2, %o2_idx : (tensor<16384xcomplex<f64>>, tensor<1xcomplex<f64>>, tensor<i32>) -> tensor<16384xcomplex<f64>>

    %re3 = stablehlo.multiply %re, %c3f : tensor<f64>
    %im3 = stablehlo.multiply %im, %c3f : tensor<f64>
    %z3 = stablehlo.complex %re3, %im3 : tensor<complex<f64>>
    %v3 = stablehlo.reshape %z3 : (tensor<complex<f64>>) -> tensor<1xcomplex<f64>>
    %i_2n = stablehlo.add %i, %c8192_i64 : tensor<i64>
    %o3_sub = stablehlo.subtract %i_2n, %c1_i64 : tensor<i64>
    %o3_rem = stablehlo.remainder %o3_sub, %c16384_i64 : tensor<i64>
    %o3_add = stablehlo.add %o3_rem, %c1_i64 : tensor<i64>
    %o3_i32 = stablehlo.convert %o3_add : (tensor<i64>) -> tensor<i32>
    %o3_idx = stablehlo.subtract %o3_i32, %c1_i32 : tensor<i32>
    %d3 = stablehlo.dynamic_update_slice %d2, %v3, %o3_idx : (tensor<16384xcomplex<f64>>, tensor<1xcomplex<f64>>, tensor<i32>) -> tensor<16384xcomplex<f64>>

    %re4 = stablehlo.multiply %re, %c4f : tensor<f64>
    %im4 = stablehlo.multiply %im, %c4f : tensor<f64>
    %z4 = stablehlo.complex %re4, %im4 : tensor<complex<f64>>
    %v4 = stablehlo.reshape %z4 : (tensor<complex<f64>>) -> tensor<1xcomplex<f64>>
    %i_3n = stablehlo.add %i, %c12288_i64 : tensor<i64>
    %o4_sub = stablehlo.subtract %i_3n, %c1_i64 : tensor<i64>
    %o4_rem = stablehlo.remainder %o4_sub, %c16384_i64 : tensor<i64>
    %o4_add = stablehlo.add %o4_rem, %c1_i64 : tensor<i64>
    %o4_i32 = stablehlo.convert %o4_add : (tensor<i64>) -> tensor<i32>
    %o4_idx = stablehlo.subtract %o4_i32, %c1_i32 : tensor<i32>
    %d4 = stablehlo.dynamic_update_slice %d3, %v4, %o4_idx : (tensor<16384xcomplex<f64>>, tensor<1xcomplex<f64>>, tensor<i32>) -> tensor<16384xcomplex<f64>>

    stablehlo.return %next, %d4 : tensor<i64>, tensor<16384xcomplex<f64>>
  }
  return %0#1 : tensor<16384xcomplex<f64>>
}

// CHECK-LABEL: func.func @offsets_complex(%arg0: tensor<4096xcomplex<f64>>) -> tensor<16384xcomplex<f64>> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[IMAG:.+]] = stablehlo.imag %arg0 : (tensor<4096xcomplex<f64>>) -> tensor<4096xf64>
// CHECK-NEXT:    %[[REAL:.+]] = stablehlo.real %arg0 : (tensor<4096xcomplex<f64>>) -> tensor<4096xf64>
// CHECK:         %[[Z4:.+]] = stablehlo.complex
// CHECK-NEXT:    %[[Z3:.+]] = stablehlo.complex
// CHECK-NEXT:    %[[Z2:.+]] = stablehlo.complex
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %arg0, %[[Z2]], %[[Z3]], %[[Z4]], dim = 0 : (tensor<4096xcomplex<f64>>, tensor<4096xcomplex<f64>>, tensor<4096xcomplex<f64>>, tensor<4096xcomplex<f64>>) -> tensor<16384xcomplex<f64>>
// CHECK-NEXT:    return %[[CAT]] : tensor<16384xcomplex<f64>>
// CHECK-NEXT:  }

// Interleaved strided stores: out[2*i] = a[i], out[2*i + 1] = 2*a[i].
func.func @interleaved_stride2(%arg0: tensor<8xf64>) -> tensor<16xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %cst0 = stablehlo.constant dense<0.0> : tensor<16xf64>
  %c2f = stablehlo.constant dense<2.0> : tensor<1xf64>
  %0:2 = stablehlo.while(%i = %c0, %out = %cst0) : tensor<i64>, tensor<16xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %arg0, %i, sizes = [1] : (tensor<8xf64>, tensor<i64>) -> tensor<1xf64>
    %v2 = stablehlo.multiply %ai, %c2f : tensor<1xf64>
    %idx0 = stablehlo.multiply %i, %c2 : tensor<i64>
    %idx1 = stablehlo.add %idx0, %c1 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %idx0 : (tensor<16xf64>, tensor<1xf64>, tensor<i64>) -> tensor<16xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %v2, %idx1 : (tensor<16xf64>, tensor<1xf64>, tensor<i64>) -> tensor<16xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16xf64>
  }
  return %0#1 : tensor<16xf64>
}

// CHECK-LABEL: func.func @interleaved_stride2(%arg0: tensor<8xf64>) -> tensor<16xf64> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[R0:.+]] = stablehlo.reshape %arg0 : (tensor<8xf64>) -> tensor<8x1xf64>
// CHECK-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[R0]], %{{.+}} : tensor<8x1xf64>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[R0]], %[[MUL]], dim = 1 : (tensor<8x1xf64>, tensor<8x1xf64>) -> tensor<8x2xf64>
// CHECK-NEXT:    %[[OUT:.+]] = stablehlo.reshape %[[CAT]] : (tensor<8x2xf64>) -> tensor<16xf64>
// CHECK-NEXT:    return %[[OUT]] : tensor<16xf64>
// CHECK-NEXT:  }

// 2D non-adjacent constant-dimension stores: out[0, i] = a[i], out[2, i] = 2*a[i].
func.func @non_adjacent_2d(%arg0: tensor<8xf64>, %init: tensor<3x8xf64>) -> tensor<3x8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c8 = stablehlo.constant dense<8> : tensor<i64>
  %c2f = stablehlo.constant dense<2.0> : tensor<1xf64>
  %0:2 = stablehlo.while(%i = %c0, %out = %init) : tensor<i64>, tensor<3x8xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %arg0, %i, sizes = [1] : (tensor<8xf64>, tensor<i64>) -> tensor<1xf64>
    %v1 = stablehlo.reshape %ai : (tensor<1xf64>) -> tensor<1x1xf64>
    %v2a = stablehlo.multiply %ai, %c2f : tensor<1xf64>
    %v2 = stablehlo.reshape %v2a : (tensor<1xf64>) -> tensor<1x1xf64>
    %d1 = stablehlo.dynamic_update_slice %out, %v1, %c0, %i : (tensor<3x8xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<3x8xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %v2, %c2, %i : (tensor<3x8xf64>, tensor<1x1xf64>, tensor<i64>, tensor<i64>) -> tensor<3x8xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<3x8xf64>
  }
  return %0#1 : tensor<3x8xf64>
}

// CHECK-LABEL: func.func @non_adjacent_2d(%arg0: tensor<8xf64>, %arg1: tensor<3x8xf64>) -> tensor<3x8xf64> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[R0:.+]] = stablehlo.reshape %arg0 : (tensor<8xf64>) -> tensor<1x8xf64>
// CHECK-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[R0]], %{{.+}} : tensor<1x8xf64>
// CHECK-NEXT:    %[[MID:.+]] = stablehlo.slice %arg1 [1:2, 0:8] : (tensor<3x8xf64>) -> tensor<1x8xf64>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %[[R0]], %[[MID]], %[[MUL]], dim = 0 : (tensor<1x8xf64>, tensor<1x8xf64>, tensor<1x8xf64>) -> tensor<3x8xf64>
// CHECK-NEXT:    return %[[CAT]] : tensor<3x8xf64>
// CHECK-NEXT:  }

// Partial coverage preserving untouched middle slice of init.
func.func @partial_coverage(%arg0: tensor<4xf64>, %init: tensor<10xf64>) -> tensor<10xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %c6 = stablehlo.constant dense<6> : tensor<i64>
  %c2f = stablehlo.constant dense<2.0> : tensor<1xf64>
  %0:2 = stablehlo.while(%i = %c0, %out = %init) : tensor<i64>, tensor<10xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %arg0, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %v2 = stablehlo.multiply %ai, %c2f : tensor<1xf64>
    %idx2 = stablehlo.add %i, %c6 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %i : (tensor<10xf64>, tensor<1xf64>, tensor<i64>) -> tensor<10xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %v2, %idx2 : (tensor<10xf64>, tensor<1xf64>, tensor<i64>) -> tensor<10xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<10xf64>
  }
  return %0#1 : tensor<10xf64>
}

// CHECK-LABEL: func.func @partial_coverage(%arg0: tensor<4xf64>, %arg1: tensor<10xf64>) -> tensor<10xf64> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[MUL:.+]] = stablehlo.multiply %arg0, %{{.+}} : tensor<4xf64>
// CHECK-NEXT:    %[[MID:.+]] = stablehlo.slice %arg1 [4:6] : (tensor<10xf64>) -> tensor<2xf64>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %arg0, %[[MID]], %[[MUL]], dim = 0 : (tensor<4xf64>, tensor<2xf64>, tensor<4xf64>) -> tensor<10xf64>
// CHECK-NEXT:    return %[[CAT]] : tensor<10xf64>
// CHECK-NEXT:  }

// Mixed loop-invariant constant and dynamic_slice stores in one chain.
func.func @mixed_const_and_slice(%arg0: tensor<4xf64>) -> tensor<8xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %cst0 = stablehlo.constant dense<0.0> : tensor<8xf64>
  %c5f = stablehlo.constant dense<5.0> : tensor<1xf64>
  %0:2 = stablehlo.while(%i = %c0, %out = %cst0) : tensor<i64>, tensor<8xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %arg0, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %idx2 = stablehlo.add %i, %c4 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %i : (tensor<8xf64>, tensor<1xf64>, tensor<i64>) -> tensor<8xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %c5f, %idx2 : (tensor<8xf64>, tensor<1xf64>, tensor<i64>) -> tensor<8xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<8xf64>
  }
  return %0#1 : tensor<8xf64>
}

// CHECK-LABEL: func.func @mixed_const_and_slice(%arg0: tensor<4xf64>) -> tensor<8xf64> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[PAD:.+]] = stablehlo.pad %arg0, %{{.+}}, low = [0], high = [4], interior = [0] : (tensor<4xf64>, tensor<f64>) -> tensor<8xf64>
// CHECK-NEXT:    return %[[PAD]] : tensor<8xf64>
// CHECK-NEXT:  }

// Directional non-conflict: out[i + 1] = a[i]; out[i] = b[i].
// d1(t_a) writes t_a + 1 and d2(t_b) writes t_b, which never collide for
// t_b < t_a, so hoisting d1 then d2 preserves final values [b0, b1, b2, b3, a3].
func.func @directional_safe(%a: tensor<4xf64>, %b: tensor<4xf64>, %init: tensor<5xf64>) -> tensor<5xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %0:2 = stablehlo.while(%i = %c0, %out = %init) : tensor<i64>, tensor<5xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %a, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %bi = stablehlo.dynamic_slice %b, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %ip1 = stablehlo.add %i, %c1 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %ip1 : (tensor<5xf64>, tensor<1xf64>, tensor<i64>) -> tensor<5xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %bi, %i : (tensor<5xf64>, tensor<1xf64>, tensor<i64>) -> tensor<5xf64>
    stablehlo.return %ip1, %d2 : tensor<i64>, tensor<5xf64>
  }
  return %0#1 : tensor<5xf64>
}

// CHECK-LABEL: func.func @directional_safe(%arg0: tensor<4xf64>, %arg1: tensor<4xf64>, %arg2: tensor<5xf64>) -> tensor<5xf64> {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[LAST:.+]] = stablehlo.slice %arg0 [3:4] : (tensor<4xf64>) -> tensor<1xf64>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %arg1, %[[LAST]], dim = 0 : (tensor<4xf64>, tensor<1xf64>) -> tensor<5xf64>
// CHECK-NEXT:    return %[[CAT]] : tensor<5xf64>
// CHECK-NEXT:  }

// Negative test: conflicting cross-iteration overwrite order.
// out[i] = a[i]; out[i + 1] = b[i] yields [a0, a1, a2, a3, b3], whereas
// hoisting d1 then d2 would wrongly yield [a0, b0, b1, b2, b3].
func.func @directional_conflict(%a: tensor<4xf64>, %b: tensor<4xf64>, %init: tensor<5xf64>) -> tensor<5xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %0:2 = stablehlo.while(%i = %c0, %out = %init) : tensor<i64>, tensor<5xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %a, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %bi = stablehlo.dynamic_slice %b, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %ip1 = stablehlo.add %i, %c1 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %i : (tensor<5xf64>, tensor<1xf64>, tensor<i64>) -> tensor<5xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %bi, %ip1 : (tensor<5xf64>, tensor<1xf64>, tensor<i64>) -> tensor<5xf64>
    stablehlo.return %ip1, %d2 : tensor<i64>, tensor<5xf64>
  }
  return %0#1 : tensor<5xf64>
}

// CHECK-LABEL: func.func @directional_conflict(
// CHECK:         stablehlo.while
// CHECK:         stablehlo.dynamic_update_slice
// CHECK:         stablehlo.dynamic_update_slice

// Negative test: out-of-bounds clamped store must not be hoisted.
func.func @oob_clamped(%a: tensor<4xf64>, %init: tensor<6xf64>) -> tensor<6xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %0:2 = stablehlo.while(%i = %c0, %out = %init) : tensor<i64>, tensor<6xf64>
  cond {
    %cond = stablehlo.compare LT, %i, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %a, %i, sizes = [1] : (tensor<4xf64>, tensor<i64>) -> tensor<1xf64>
    %idx = stablehlo.add %i, %c4 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %idx : (tensor<6xf64>, tensor<1xf64>, tensor<i64>) -> tensor<6xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d1 : tensor<i64>, tensor<6xf64>
  }
  return %0#1 : tensor<6xf64>
}

// CHECK-LABEL: func.func @oob_clamped(
// CHECK:         stablehlo.while
// CHECK:         stablehlo.dynamic_update_slice

// Negative test: recurrence stored in the middle of a DUS chain must keep the
// loop and must not speculatively materialize forked branches.
func.func @mixed_recurrence_chain(%a: tensor<16xf64>, %init: tensor<48xf64>) -> (tensor<48xf64>, tensor<f64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c16 = stablehlo.constant dense<16> : tensor<i64>
  %c32 = stablehlo.constant dense<32> : tensor<i64>
  %cst0 = stablehlo.constant dense<0.0> : tensor<f64>
  %c2f = stablehlo.constant dense<2.0> : tensor<1xf64>
  %c3f = stablehlo.constant dense<3.0> : tensor<1xf64>
  %0:3 = stablehlo.while(%i = %c0, %out = %init, %acc = %cst0) : tensor<i64>, tensor<48xf64>, tensor<f64>
  cond {
    %cond = stablehlo.compare LT, %i, %c16 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %a, %i, sizes = [1] : (tensor<16xf64>, tensor<i64>) -> tensor<1xf64>
    %v1 = stablehlo.multiply %ai, %c2f : tensor<1xf64>
    %v3 = stablehlo.multiply %ai, %c3f : tensor<1xf64>
    %ais = stablehlo.reshape %ai : (tensor<1xf64>) -> tensor<f64>
    %acc_sin = stablehlo.sine %acc : tensor<f64>
    %acc_next = stablehlo.add %acc_sin, %ais : tensor<f64>
    %acc_1 = stablehlo.reshape %acc_next : (tensor<f64>) -> tensor<1xf64>
    %idx2 = stablehlo.add %i, %c16 : tensor<i64>
    %idx3 = stablehlo.add %i, %c32 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %v1, %i : (tensor<48xf64>, tensor<1xf64>, tensor<i64>) -> tensor<48xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %acc_1, %idx2 : (tensor<48xf64>, tensor<1xf64>, tensor<i64>) -> tensor<48xf64>
    %d3 = stablehlo.dynamic_update_slice %d2, %v3, %idx3 : (tensor<48xf64>, tensor<1xf64>, tensor<i64>) -> tensor<48xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d3, %acc_next : tensor<i64>, tensor<48xf64>, tensor<f64>
  }
  return %0#1, %0#2 : tensor<48xf64>, tensor<f64>
}

// CHECK-LABEL: func.func @mixed_recurrence_chain(
// CHECK-NOT:     stablehlo.multiply {{.*}} : tensor<16xf64>
// CHECK:         stablehlo.while
// CHECK:         stablehlo.multiply {{.*}} : tensor<1xf64>
// CHECK:         stablehlo.multiply {{.*}} : tensor<1xf64>

// Multi-store chain combined with a reduction in the same loop.
func.func @multi_store_and_reduce(%a: tensor<16xf64>) -> (tensor<32xf64>, tensor<f64>) {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c16 = stablehlo.constant dense<16> : tensor<i64>
  %cst0 = stablehlo.constant dense<0.0> : tensor<f64>
  %init = stablehlo.constant dense<0.0> : tensor<32xf64>
  %c2f = stablehlo.constant dense<2.0> : tensor<1xf64>
  %0:3 = stablehlo.while(%i = %c0, %out = %init, %acc = %cst0) : tensor<i64>, tensor<32xf64>, tensor<f64>
  cond {
    %cond = stablehlo.compare LT, %i, %c16 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %ai = stablehlo.dynamic_slice %a, %i, sizes = [1] : (tensor<16xf64>, tensor<i64>) -> tensor<1xf64>
    %v2 = stablehlo.multiply %ai, %c2f : tensor<1xf64>
    %ais = stablehlo.reshape %ai : (tensor<1xf64>) -> tensor<f64>
    %acc_next = stablehlo.add %acc, %ais : tensor<f64>
    %idx2 = stablehlo.add %i, %c16 : tensor<i64>
    %d1 = stablehlo.dynamic_update_slice %out, %ai, %i : (tensor<32xf64>, tensor<1xf64>, tensor<i64>) -> tensor<32xf64>
    %d2 = stablehlo.dynamic_update_slice %d1, %v2, %idx2 : (tensor<32xf64>, tensor<1xf64>, tensor<i64>) -> tensor<32xf64>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2, %acc_next : tensor<i64>, tensor<32xf64>, tensor<f64>
  }
  return %0#1, %0#2 : tensor<32xf64>, tensor<f64>
}

// CHECK-LABEL: func.func @multi_store_and_reduce(%arg0: tensor<16xf64>) -> (tensor<32xf64>, tensor<f64>) {
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[MUL:.+]] = stablehlo.multiply %arg0, %{{.+}} : tensor<16xf64>
// CHECK-NEXT:    %[[RED:.+]] = stablehlo.reduce(%arg0 init: %{{.+}}) applies stablehlo.add across dimensions = [0] : (tensor<16xf64>, tensor<f64>) -> tensor<f64>
// CHECK-NEXT:    %[[CAT:.+]] = stablehlo.concatenate %arg0, %[[MUL]], dim = 0 : (tensor<16xf64>, tensor<16xf64>) -> tensor<32xf64>
// CHECK-NEXT:    return %[[CAT]], %[[RED]] : tensor<32xf64>, tensor<f64>
// CHECK-NEXT:  }
