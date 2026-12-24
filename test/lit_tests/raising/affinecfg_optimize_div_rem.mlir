// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// 0 <= lhs < rhs simplifies `divui lhs, rhs` to 0.
func.func @divui_lt_divisor_to_zero(%out: memref<4xindex>) {
  %c4 = arith.constant 4 : index
  affine.parallel (%i) = (0) to (4) {
    %q = arith.divui %i, %c4 : index
    affine.store %q, %out[%i] : memref<4xindex>
  }
  return
}

// CHECK-LABEL: func.func @divui_lt_divisor_to_zero
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-NOT:     arith.divui
// CHECK:         affine.store %[[C0]], %arg0

// -----

// Power-of-two divisor with `muli nuw` and `0 <= b < d`: `a * d + b` cannot
// wrap unsigned even without `nuw` on `addi`, so `(a * d + b) divui d -> a`.
func.func @divui_pow2_no_sum_nuw(%out: memref<8x4xindex>) {
  %c4 = arith.constant 4 : index
  affine.parallel (%a, %b) = (0, 0) to (8, 4) {
    %mul = arith.muli %a, %c4 overflow<nuw> : index
    %sum = arith.addi %mul, %b : index
    %q = arith.divui %sum, %c4 : index
    affine.store %q, %out[%a, %b] : memref<8x4xindex>
  }
  return
}

// CHECK-LABEL: func.func @divui_pow2_no_sum_nuw
// CHECK-NOT:     arith.divui
// CHECK:         affine.parallel (%[[A:.+]], %[[B:.+]]) = (0, 0) to (8, 4)
// CHECK:           affine.store %[[A]], %arg0[%[[A]], %[[B]]]

// -----

// Non-power-of-two divisor with `muli nuw` and `addi nuw` and constant
// multiple `6 = 2 * 3`: `(a * 6 + b) divui 3 -> a * 2 + (b divui 3)` (and
// when `0 <= b < 3`, directly `a * 2`).
func.func @divui_non_pow2_multiple_nuw(%out: memref<8x3xi64>, %out2: memref<8x10xi64>) {
  %c6 = arith.constant 6 : i64
  %c3 = arith.constant 3 : i64
  affine.parallel (%a, %b) = (0, 0) to (8, 3) {
    %ai = arith.index_castui %a : index to i64
    %bi = arith.index_castui %b : index to i64
    %mul = arith.muli %c6, %ai overflow<nuw> : i64
    %sum = arith.addi %mul, %bi overflow<nuw> : i64
    %q = arith.divui %sum, %c3 : i64
    affine.store %q, %out[%a, %b] : memref<8x3xi64>
  }
  affine.parallel (%a, %b) = (0, 0) to (8, 10) {
    %ai = arith.index_castui %a : index to i64
    %bi = arith.index_castui %b : index to i64
    %mul = arith.muli %ai, %c6 overflow<nuw> : i64
    %sum = arith.addi %mul, %bi overflow<nuw> : i64
    %q = arith.divui %sum, %c3 : i64
    affine.store %q, %out2[%a, %b] : memref<8x10xi64>
  }
  return
}

// CHECK-LABEL: func.func @divui_non_pow2_multiple_nuw
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : index
// CHECK-DAG:     %[[C3:.+]] = arith.constant 3 : index
// CHECK:         affine.parallel (%[[A1:.+]], %[[B1:.+]]) = (0, 0) to (8, 3)
// CHECK-NOT:       arith.divui
// CHECK:           %[[Q1:.+]] = arith.muli %[[A1]], %[[C2]] : index
// CHECK:           %[[QI1:.+]] = arith.index_castui %[[Q1]] : index to i64
// CHECK:           affine.store %[[QI1]], %arg0[%[[A1]], %[[B1]]]
// CHECK:         affine.parallel (%[[A2:.+]], %[[B2:.+]]) = (0, 0) to (8, 10)
// CHECK:           %[[Q2:.+]] = arith.muli %[[A2]], %[[C2]] : index
// CHECK:           %[[BDIV:.+]] = arith.divui %[[B2]], %[[C3]] : index
// CHECK:           %[[RES2:.+]] = arith.addi %[[Q2]], %[[BDIV]] : index
// CHECK:           %[[RES2I:.+]] = arith.index_castui %[[RES2]] : index to i64
// CHECK:           affine.store %[[RES2I]], %arg1[%[[A2]], %[[B2]]]

// -----

// Direct integer `divui` with non-power-of-two multiple `6 = 2 * 3` and `nuw`.
func.func @divui_int_non_pow2_multiple_nuw(%a: i64, %b: i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %c3 = arith.constant 3 : i64
  %mul = arith.muli %c6, %a overflow<nuw> : i64
  %sum = arith.addi %mul, %b overflow<nuw> : i64
  %q = arith.divui %sum, %c3 : i64
  return %q : i64
}

// CHECK-LABEL: func.func @divui_int_non_pow2_multiple_nuw(%arg0: i64, %arg1: i64) -> i64
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : i64
// CHECK-DAG:     %[[C3:.+]] = arith.constant 3 : i64
// CHECK:         %[[Q:.+]] = arith.muli %arg0, %[[C2]] overflow<nuw> : i64
// CHECK:         %[[R:.+]] = arith.divui %arg1, %[[C3]] : i64
// CHECK:         %[[S:.+]] = arith.addi %[[Q]], %[[R]] overflow<nuw> : i64
// CHECK:         return %[[S]] : i64

// -----

// Lossless `index_castui : index -> i64` is peeled for both `divui` and
// `remui`, matching the IR emitted by `SplitParallelInductions`.
func.func @divui_remui_through_index_castui(%out_q: memref<4x2xi64>, %out_r: memref<4x2xi64>) {
  %c2 = arith.constant 2 : index
  %c2_i64 = arith.constant 2 : i64
  affine.parallel (%a, %b) = (0, 0) to (4, 2) {
    %mul = arith.muli %a, %c2 overflow<nuw> : index
    %sum = arith.addi %mul, %b overflow<nuw> : index
    %cast = arith.index_castui %sum : index to i64
    %q = arith.divui %cast, %c2_i64 : i64
    %r = arith.remui %cast, %c2_i64 : i64
    affine.store %q, %out_q[%a, %b] : memref<4x2xi64>
    affine.store %r, %out_r[%a, %b] : memref<4x2xi64>
  }
  return
}

// CHECK-LABEL: func.func @divui_remui_through_index_castui
// CHECK-NOT:     arith.divui
// CHECK-NOT:     arith.remui
// CHECK:         affine.parallel (%[[A:.+]], %[[B:.+]]) = (0, 0) to (4, 2)
// CHECK-DAG:       %[[AQ:.+]] = arith.index_castui %[[A]] : index to i64
// CHECK-DAG:       %[[BR:.+]] = arith.index_castui %[[B]] : index to i64
// CHECK:           affine.store %[[AQ]], %arg0[%[[A]], %[[B]]]
// CHECK:           affine.store %[[BR]], %arg1[%[[A]], %[[B]]]

// -----

// `remui` matches commutative `muli` and constant multiples of the divisor.
func.func @remui_commutative_multiple(%a: i64, %b: i64) -> i64 {
  %c6 = arith.constant 6 : i64
  %c2 = arith.constant 2 : i64
  %mul = arith.muli %c6, %a : i64
  %sum = arith.addi %b, %mul : i64
  %r = arith.remui %sum, %c2 : i64
  return %r : i64
}

// CHECK-LABEL: func.func @remui_commutative_multiple(%arg0: i64, %arg1: i64) -> i64
// CHECK-NOT:     arith.muli
// CHECK-NOT:     arith.addi
// CHECK:         %[[R:.+]] = arith.remui %arg1, %c2_i64 : i64
// CHECK:         return %[[R]] : i64

// -----

// Negative: missing `nuw` on `muli` must NOT fold `divui`.
func.func @divui_missing_mul_nuw(%a: i8, %b: i8) -> i8 {
  %c4 = arith.constant 4 : i8
  %c3 = arith.constant 3 : i8
  %b_small = arith.andi %b, %c3 : i8
  %mul = arith.muli %a, %c4 : i8
  %sum = arith.addi %mul, %b_small overflow<nuw> : i8
  %q = arith.divui %sum, %c4 : i8
  return %q : i8
}

// CHECK-LABEL: func.func @divui_missing_mul_nuw
// CHECK:         arith.muli
// CHECK:         arith.addi
// CHECK:         arith.divui

// -----

// Negative: non-power-of-two divisor without `nuw` on `addi` can wrap unsigned
// (e.g. in i8, `85 * 3 = 255` is nuw, but `255 + 1 = 0` wraps!) and must NOT fold.
func.func @divui_non_pow2_missing_sum_nuw(%a: i8, %out: memref<3xi8>) {
  %c3 = arith.constant 3 : i8
  affine.parallel (%b) = (0) to (3) {
    %bi = arith.index_castui %b : index to i8
    %mul = arith.muli %a, %c3 overflow<nuw> : i8
    %sum = arith.addi %mul, %bi : i8
    %q = arith.divui %sum, %c3 : i8
    affine.store %q, %out[%b] : memref<3xi8>
  }
  return
}

// CHECK-LABEL: func.func @divui_non_pow2_missing_sum_nuw
// CHECK:         arith.muli %arg0, %c3_i8 overflow<nuw> : i8
// CHECK:         arith.addi
// CHECK:         arith.divui %{{.+}}, %c3_i8 : i8

// -----

// Negative: power-of-two divisor without `nuw` on `addi` and unbounded `b`
// (not known `< 4`) can wrap unsigned and must NOT fold.
func.func @divui_pow2_unbounded_b_no_sum_nuw(%a: i8, %b: i8) -> i8 {
  %c4 = arith.constant 4 : i8
  %mul = arith.muli %a, %c4 overflow<nuw> : i8
  %sum = arith.addi %mul, %b : i8
  %q = arith.divui %sum, %c4 : i8
  return %q : i8
}

// CHECK-LABEL: func.func @divui_pow2_unbounded_b_no_sum_nuw
// CHECK:         arith.muli %arg0, %c4_i8 overflow<nuw> : i8
// CHECK:         arith.addi
// CHECK:         arith.divui %{{.+}}, %c4_i8 : i8

// -----

// Negative: narrowing `index_castui : index -> i32` is NOT lossless and must
// not be peeled.
func.func @divui_narrow_index_castui(%out: memref<4x2xi32>) {
  %c2 = arith.constant 2 : index
  %c2_i32 = arith.constant 2 : i32
  affine.parallel (%a, %b) = (0, 0) to (4, 2) {
    %mul = arith.muli %a, %c2 overflow<nuw> : index
    %sum = arith.addi %mul, %b overflow<nuw> : index
    %cast = arith.index_castui %sum : index to i32
    %q = arith.divui %cast, %c2_i32 : i32
    affine.store %q, %out[%a, %b] : memref<4x2xi32>
  }
  return
}

// CHECK-LABEL: func.func @divui_narrow_index_castui
// CHECK:         arith.index_castui %{{.+}} : index to i32
// CHECK:         arith.divui %{{.+}}, %c2_i32 : i32

// -----

// Negative: divisor 0, negative `index` constant, and vector `divui` must not
// fold or crash.
func.func @divui_edge_cases(%a: index, %b: index, %va: vector<4xi64>, %vb: vector<4xi64>) -> (index, index, vector<4xi64>) {
  %c0 = arith.constant 0 : index
  %cm4 = arith.constant -4 : index
  %c4 = arith.constant 4 : index
  %m0 = arith.muli %a, %c0 overflow<nuw> : index
  %s0 = arith.addi %m0, %b overflow<nuw> : index
  %q0 = arith.divui %s0, %c0 : index
  %mm = arith.muli %a, %cm4 overflow<nuw> : index
  %sm = arith.addi %mm, %b overflow<nuw> : index
  %qm = arith.divui %sm, %c4 : index
  %qv = arith.divui %va, %vb : vector<4xi64>
  return %q0, %qm, %qv : index, index, vector<4xi64>
}

// CHECK-LABEL: func.func @divui_edge_cases
// CHECK:         arith.divui %{{.+}}, %c0 : index
// CHECK:         arith.divui %{{.+}}, %c4 : index
// CHECK:         arith.divui %arg2, %arg3 : vector<4xi64>

// -----

// Wide `i128` divisors `>= 2^64` must not crash `ValueOrInt` or constant
// emission, and `(a * 2^65 + b) divui 2^64` folds cleanly.
func.func @divui_remui_i128(%a: i128, %b: i128) -> (i128, i128) {
  %d = arith.constant 18446744073709551616 : i128
  %d2 = arith.constant 36893488147419103232 : i128
  %mul = arith.muli %a, %d2 overflow<nuw> : i128
  %sum = arith.addi %mul, %b overflow<nuw> : i128
  %q = arith.divui %sum, %d : i128
  %r = arith.remui %sum, %d : i128
  return %q, %r : i128, i128
}

// CHECK-LABEL: func.func @divui_remui_i128(%arg0: i128, %arg1: i128) -> (i128, i128)
// CHECK-DAG:     %[[C2:.+]] = arith.constant 2 : i128
// CHECK-DAG:     %[[D:.+]] = arith.constant 18446744073709551616 : i128
// CHECK:         %[[Q1:.+]] = arith.muli %arg0, %[[C2]] overflow<nuw> : i128
// CHECK:         %[[Q2:.+]] = arith.divui %arg1, %[[D]] : i128
// CHECK:         %[[Q:.+]] = arith.addi %[[Q1]], %[[Q2]] overflow<nuw> : i128
// CHECK:         %[[R:.+]] = arith.remui %arg1, %[[D]] : i128
// CHECK:         return %[[Q]], %[[R]] : i128, i128

// -----

// `index` constant `2^32 + 1` truncates to `1` on 32-bit `index` targets, so
// `divui %iv, 4294967297` for `iv in [0, 4)` must NOT fold to 0.
func.func @divui_large_index_const_not_folded(%out: memref<4xindex>) {
  %big = arith.constant 4294967297 : index
  affine.parallel (%i) = (0) to (4) {
    %q = arith.divui %i, %big : index
    affine.store %q, %out[%i] : memref<4xindex>
  }
  return
}

// CHECK-LABEL: func.func @divui_large_index_const_not_folded
// CHECK:         arith.divui %{{.+}}, %c4294967297 : index

// -----

// `scf.for unsigned` with `ub = 255` (`-1` signed in `i8`) reaches values
// `>= 128`, so `divui %i, 128` must NOT assume `%i < -1` or fold to 0.
func.func @divui_scf_for_unsigned_i8(%out: memref<256xi8>) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c128 = arith.constant 128 : i8
  %c255 = arith.constant 255 : i8
  scf.for unsigned %i = %c0 to %c255 step %c1 : i8 {
    %q = arith.divui %i, %c128 : i8
    %idx = arith.index_castui %i : i8 to index
    memref.store %q, %out[%idx] : memref<256xi8>
  }
  return
}

// CHECK-LABEL: func.func @divui_scf_for_unsigned_i8
// CHECK:         arith.divui %{{.+}}, %c-128_i8 : i8

// -----

// Dynamic divisor `%d` still folds in both `divui` (with `nuw`) and `remui`.
func.func @divui_remui_dynamic_divisor(%a: i64, %b: i64, %d: i64) -> (i64, i64) {
  %mul = arith.muli %a, %d overflow<nuw> : i64
  %sum = arith.addi %mul, %b overflow<nuw> : i64
  %q = arith.divui %sum, %d : i64
  %r = arith.remui %sum, %d : i64
  return %q, %r : i64, i64
}

// CHECK-LABEL: func.func @divui_remui_dynamic_divisor(%arg0: i64, %arg1: i64, %arg2: i64) -> (i64, i64)
// CHECK-NOT:     arith.muli
// CHECK:         %[[BDIV:.+]] = arith.divui %arg1, %arg2 : i64
// CHECK:         %[[Q:.+]] = arith.addi %arg0, %[[BDIV]] overflow<nuw> : i64
// CHECK:         %[[R:.+]] = arith.remui %arg1, %arg2 : i64
// CHECK:         return %[[Q]], %[[R]] : i64, i64

// -----

// High-bit unsigned divisor (`128 : i8`, i.e., `-128` signed) folds cleanly
// without treating it as negative.
func.func @divui_remui_high_bit_i8(%a: i8, %b: i8) -> (i8, i8) {
  %c128 = arith.constant 128 : i8
  %mul = arith.muli %a, %c128 overflow<nuw> : i8
  %sum = arith.addi %mul, %b overflow<nuw> : i8
  %q = arith.divui %sum, %c128 : i8
  %r = arith.remui %sum, %c128 : i8
  return %q, %r : i8, i8
}

// CHECK-LABEL: func.func @divui_remui_high_bit_i8(%arg0: i8, %arg1: i8) -> (i8, i8)
// CHECK-NOT:     arith.muli
// CHECK:         %[[BDIV:.+]] = arith.divui %arg1, %c-128_i8 : i8
// CHECK:         %[[Q:.+]] = arith.addi %arg0, %[[BDIV]] overflow<nuw> : i8
// CHECK:         %[[R:.+]] = arith.remui %arg1, %c-128_i8 : i8
// CHECK:         return %[[Q]], %[[R]] : i8, i8

// -----

// Non-power-of-two divisor `3` through lossless `index_castui : index -> i64`.
func.func @divui_remui_non_pow2_through_index_castui(%out_q: memref<4x3xi64>, %out_r: memref<4x3xi64>) {
  %c3 = arith.constant 3 : index
  %c3_i64 = arith.constant 3 : i64
  affine.parallel (%a, %b) = (0, 0) to (4, 3) {
    %mul = arith.muli %a, %c3 overflow<nuw> : index
    %sum = arith.addi %mul, %b overflow<nuw> : index
    %cast = arith.index_castui %sum : index to i64
    %q = arith.divui %cast, %c3_i64 : i64
    %r = arith.remui %cast, %c3_i64 : i64
    affine.store %q, %out_q[%a, %b] : memref<4x3xi64>
    affine.store %r, %out_r[%a, %b] : memref<4x3xi64>
  }
  return
}

// CHECK-LABEL: func.func @divui_remui_non_pow2_through_index_castui
// CHECK-NOT:     arith.divui
// CHECK-NOT:     arith.remui
// CHECK:         affine.parallel (%[[A:.+]], %[[B:.+]]) = (0, 0) to (4, 3)
// CHECK-DAG:       %[[AQ:.+]] = arith.index_castui %[[A]] : index to i64
// CHECK-DAG:       %[[BR:.+]] = arith.index_castui %[[B]] : index to i64
// CHECK:           affine.store %[[AQ]], %arg0[%[[A]], %[[B]]]
// CHECK:           affine.store %[[BR]], %arg1[%[[A]], %[[B]]]

// -----

// End-to-end: `SplitParallelInductions` splits `%i in [0, 12)` into `(4, 3)`
// with `nuw` on the recombined `q * 3 + r` (when `%ci` also has a non-div/rem
// use), enabling `OptimizeDiv` and `OptimizeRem` to eliminate `divui`/`remui`
// through `index_castui`.
func.func @split_parallel_inductions_eliminates_div_rem(%x: memref<4x3x16xf64>, %out_raw: memref<4x3x16xi64>, %out_q: memref<4x3x16xi64>, %out_r: memref<4x3x16xi64>) {
  %c3_i64 = arith.constant 3 : i64
  affine.parallel (%i, %j) = (0, 0) to (12, 16) {
    %v = affine.load %x[%i floordiv 3, %i mod 3, %j] : memref<4x3x16xf64>
    %ci = arith.index_castui %i : index to i64
    %q = arith.divui %ci, %c3_i64 : i64
    %r = arith.remui %ci, %c3_i64 : i64
    affine.store %v, %x[%i floordiv 3, %i mod 3, %j] : memref<4x3x16xf64>
    affine.store %ci, %out_raw[%i floordiv 3, %i mod 3, %j] : memref<4x3x16xi64>
    affine.store %q, %out_q[%i floordiv 3, %i mod 3, %j] : memref<4x3x16xi64>
    affine.store %r, %out_r[%i floordiv 3, %i mod 3, %j] : memref<4x3x16xi64>
  }
  return
}

// CHECK-LABEL: func.func @split_parallel_inductions_eliminates_div_rem
// CHECK-NOT:     arith.divui
// CHECK-NOT:     arith.remui
// CHECK:         affine.parallel (%[[Q:.+]], %[[J:.+]], %[[R:.+]]) = (0, 0, 0) to (4, 16, 3)
// CHECK:           %[[M:.+]] = arith.muli %[[Q]], %c3 overflow<nuw> : index
// CHECK:           %[[S:.+]] = arith.addi %[[M]], %[[R]] overflow<nuw> : index
// CHECK-DAG:       %[[SI:.+]] = arith.index_castui %[[S]] : index to i64
// CHECK-DAG:       %[[QI:.+]] = arith.index_castui %[[Q]] : index to i64
// CHECK-DAG:       %[[RI:.+]] = arith.index_castui %[[R]] : index to i64
// CHECK:           affine.store %[[SI]], %arg1[%[[Q]], %[[R]], %[[J]]]
// CHECK:           affine.store %[[QI]], %arg2[%[[Q]], %[[R]], %[[J]]]
// CHECK:           affine.store %[[RI]], %arg3[%[[Q]], %[[R]], %[[J]]]
