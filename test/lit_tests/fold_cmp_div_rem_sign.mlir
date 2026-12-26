// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(simplify-affine-exprs)" --split-input-file %s | FileCheck %s

// `arith.remsi` on a potentially negative value can be negative (e.g.
// `remsi(-1, 40) == -1`), so neither `remsi %x, 40 < 0` nor
// `ult(remsi %x, 40, 40)` may fold to a constant.
func.func @remsi_unknown_sign_must_not_fold(%in: memref<10xi64>, %out_slt: memref<10xi1>, %out_ult: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %x = affine.load %in[%i] : memref<10xi64>
    %r = arith.remsi %x, %c40 : i64
    %neg = arith.cmpi slt, %r, %c0 : i64
    %inb = arith.cmpi ult, %r, %c40 : i64
    affine.store %neg, %out_slt[%i] : memref<10xi1>
    affine.store %inb, %out_ult[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @remsi_unknown_sign_must_not_fold
// CHECK:         %[[C0:.+]] = arith.constant 0 : i64
// CHECK:         %[[C40:.+]] = arith.constant 40 : i64
// CHECK:         %[[R:.+]] = arith.remsi %{{.+}}, %[[C40]] : i64
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[R]], %[[C0]] : i64
// CHECK:         %[[INB:.+]] = arith.cmpi ult, %[[R]], %[[C40]] : i64
// CHECK:         affine.store %[[NEG]]
// CHECK:         affine.store %[[INB]]

// -----

// `arith.divsi` on a negative dividend truncates toward zero (`divsi(-1, 40)
// == 0`), unlike Euclidean `floordiv(-1, 40) == -1`, so `divsi(-1 - %i, 40) < 0`
// must not fold to `true`.
func.func @divsi_negative_must_not_fold(%out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %x = arith.subi %cm1, %ii : i64
    %q = arith.divsi %x, %c40 : i64
    %neg = arith.cmpi slt, %q, %c0 : i64
    affine.store %neg, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @divsi_negative_must_not_fold
// CHECK:         %[[C0:.+]] = arith.constant 0 : i64
// CHECK:         %[[Q:.+]] = arith.divsi %{{.+}}, %{{.+}} : i64
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %[[Q]], %[[C0]] : i64
// CHECK:         affine.store %[[NEG]]

// -----

// Negative (constant or dynamic) divisors must not fold as Euclidean
// floordiv/mod.
func.func @negative_divisor_must_not_fold(%d: i64, %out_div: memref<10xi1>, %out_rem: memref<10xi1>, %out_dyn: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm4 = arith.constant -4 : i64
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %q = arith.divsi %ii, %cm4 : i64
    %r = arith.remsi %ii, %cm4 : i64
    %c1 = arith.cmpi sge, %q, %c0 : i64
    %c2 = arith.cmpi sge, %r, %c0 : i64
    affine.store %c1, %out_div[%i] : memref<10xi1>
    affine.store %c2, %out_rem[%i] : memref<10xi1>

    %qd = arith.divsi %ii, %d : i64
    %c3 = arith.cmpi sge, %qd, %c0 : i64
    affine.store %c3, %out_dyn[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @negative_divisor_must_not_fold
// CHECK:         %[[Q:.+]] = arith.divsi
// CHECK:         %[[R:.+]] = arith.remsi
// CHECK:         %[[C1:.+]] = arith.cmpi sge, %[[Q]],
// CHECK:         %[[C2:.+]] = arith.cmpi sge, %[[R]],
// CHECK:         affine.store %[[C1]]
// CHECK:         affine.store %[[C2]]
// CHECK:         %[[QD:.+]] = arith.divsi
// CHECK:         %[[C3:.+]] = arith.cmpi sge, %[[QD]],
// CHECK:         affine.store %[[C3]]

// -----

// `divui`, `remui`, and `shrui` on provably negative (high-bit) signed values
// must not fold using signed Euclidean semantics: `divui(-1 - i, 40)` and
// `shrui(-1 - i, 1)` are large positive signed i64 values, not negative.
func.func @unsigned_div_rem_shr_negative_must_not_fold(%out_du: memref<10xi1>, %out_ru: memref<10xi1>, %out_su: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c1 = arith.constant 1 : i64
  %c40 = arith.constant 40 : i64
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %neg = arith.subi %cm1, %ii : i64
    %du = arith.divui %neg, %c40 : i64
    %ru = arith.remui %neg, %c40 : i64
    %su = arith.shrui %neg, %c1 : i64
    %c_du = arith.cmpi slt, %du, %c0 : i64
    %c_ru = arith.cmpi slt, %ru, %c0 : i64
    %c_su = arith.cmpi slt, %su, %c0 : i64
    affine.store %c_du, %out_du[%i] : memref<10xi1>
    affine.store %c_ru, %out_ru[%i] : memref<10xi1>
    affine.store %c_su, %out_su[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @unsigned_div_rem_shr_negative_must_not_fold
// CHECK:         %[[DU:.+]] = arith.divui
// CHECK:         %[[RU:.+]] = arith.remui
// CHECK:         %[[SU:.+]] = arith.shrui
// CHECK:         %[[CDU:.+]] = arith.cmpi slt, %[[DU]],
// CHECK:         %[[CRU:.+]] = arith.cmpi slt, %[[RU]],
// CHECK:         %[[CSU:.+]] = arith.cmpi slt, %[[SU]],
// CHECK:         affine.store %[[CDU]]
// CHECK:         affine.store %[[CRU]]
// CHECK:         affine.store %[[CSU]]

// -----

// `extui` and `index_castui` on negative values (and on `i1` constant `true`,
// whose `ConstantIntOp::value()` is `-1`) must not be modeled as negative.
func.func @extui_and_index_castui_must_not_fold(%out_ext: memref<10xi1>, %out_i1: memref<10xi1>, %out_cast: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %c0_idx = arith.constant 0 : index
  %cm1 = arith.constant -1 : i32
  %true = arith.constant true
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i32
    %x = arith.subi %cm1, %ii : i32
    %z = arith.extui %x : i32 to i64
    %c_ext = arith.cmpi slt, %z, %c0 : i64
    affine.store %c_ext, %out_ext[%i] : memref<10xi1>

    %z1 = arith.extui %true : i1 to i64
    %c_i1 = arith.cmpi slt, %z1, %c0 : i64
    affine.store %c_i1, %out_i1[%i] : memref<10xi1>

    %ci = arith.index_castui %x : i32 to index
    %c_cast = arith.cmpi slt, %ci, %c0_idx : index
    affine.store %c_cast, %out_cast[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @extui_and_index_castui_must_not_fold
// CHECK:         %[[Z:.+]] = arith.extui %{{.+}} : i32 to i64
// CHECK:         %[[CEXT:.+]] = arith.cmpi slt, %[[Z]],
// CHECK:         affine.store %[[CEXT]]
// CHECK:         %[[FALSE:.+]] = arith.constant false
// CHECK:         affine.store %[[FALSE]]
// CHECK:         %[[CI:.+]] = arith.index_castui %{{.+}} : i32 to index
// CHECK:         %[[CCAST:.+]] = arith.cmpi slt, %[[CI]],
// CHECK:         affine.store %[[CCAST]]

// -----

// Lowered Euclidean floordiv `select` wrapping `remsi` on an unknown-sign
// value must not fold to 0.
func.func @lowered_div_wrapping_remsi_must_not_fold(%x: i64, %out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c40 = arith.constant 40 : i64
  %r = arith.remsi %x, %c40 : i64
  affine.parallel (%i) = (0) to (10) {
    %neg = arith.cmpi slt, %r, %c0 : i64
    %inv = arith.subi %cm1, %r : i64
    %num = arith.select %neg, %inv, %r : i64
    %q0 = arith.divsi %num, %c40 : i64
    %qneg = arith.subi %cm1, %q0 : i64
    %q = arith.select %neg, %qneg, %q0 : i64
    %eq = arith.cmpi eq, %q, %c0 : i64
    affine.store %eq, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @lowered_div_wrapping_remsi_must_not_fold
// CHECK:         %[[EQ:.+]] = arith.cmpi eq, %{{.+}}, %{{.+}} : i64
// CHECK:         affine.store %[[EQ]]

// -----

// An `affine.apply` in an enclosing `affine.if` dim position wrapping a
// top-level `remsi` must not bypass the sign check via `dimPos`.
func.func @dimpos_affine_if_remsi_must_not_fold(%x: i64, %out: memref<10xi1>) {
  %c0 = arith.constant 0 : index
  %c40 = arith.constant 40 : i64
  %r = arith.remsi %x, %c40 : i64
  %ri = arith.index_cast %r : i64 to index
  affine.parallel (%i) = (0) to (10) {
    %d = affine.apply affine_map<(d0)[s0] -> (d0 + s0)>(%i)[%ri]
    affine.if affine_set<(d0) : (d0 + 100 >= 0)>(%d) {
      %neg = arith.cmpi slt, %d, %c0 : index
      affine.store %neg, %out[%i] : memref<10xi1>
    }
  }
  return
}

// CHECK-LABEL: func.func @dimpos_affine_if_remsi_must_not_fold
// CHECK:         %[[NEG:.+]] = arith.cmpi slt, %{{.+}}, %{{.+}} : index
// CHECK:         affine.store %[[NEG]]

// -----

// `pruneParallelBounds` must not prune `0` from `max(0, remsi(%x, 40))` when
// `%x` has unknown sign (`remsi(-1, 40) == -1 < 0`).
func.func @prune_parallel_bounds_remsi_must_not_prune(%x: i64, %out: memref<40xf64>) {
  %cst = arith.constant 1.0 : f64
  %c40 = arith.constant 40 : i64
  %r = arith.remsi %x, %c40 : i64
  %r_idx = arith.index_cast %r : i64 to index
  affine.parallel (%i) = (max(0, symbol(%r_idx))) to (40) {
    affine.store %cst, %out[%i] : memref<40xf64>
  }
  return
}

// CHECK-LABEL: func.func @prune_parallel_bounds_remsi_must_not_prune
// CHECK:         affine.parallel (%{{.+}}) = (max(0, symbol(%{{.+}}))) to (40)

// -----

// Positive: when `%x` is provably non-negative on an enclosing domain,
// `pruneParallelBounds` still prunes `0` from `max(0, remsi(%x, 40))`.
func.func @prune_parallel_bounds_nonneg_remsi_prunes(%x: index, %out: memref<40xf64>) {
  %cst = arith.constant 1.0 : f64
  %c40 = arith.constant 40 : i64
  %xi = arith.index_cast %x : index to i64
  %r = arith.remsi %xi, %c40 : i64
  %r_idx = arith.index_cast %r : i64 to index
  affine.if affine_set<()[s0] : (s0 >= 0)>()[%x] {
    affine.parallel (%i) = (max(0, symbol(%r_idx))) to (40) {
      affine.store %cst, %out[%i] : memref<40xf64>
    }
  }
  return
}

// CHECK-LABEL: func.func @prune_parallel_bounds_nonneg_remsi_prunes
// CHECK:         affine.parallel (%{{.+}}) = (symbol(%{{.+}})) to (40)

// -----

// Positive: unknown-sign `divsi` stays opaque instead of aborting composition,
// so `q < q + 1` still folds to `true`.
func.func @opaque_divsi_self_relation_still_folds(%x: i64, %out: memref<10xi1>) {
  %c1 = arith.constant 1 : i64
  %c40 = arith.constant 40 : i64
  %q = arith.divsi %x, %c40 : i64
  affine.parallel (%i) = (0) to (10) {
    %q1 = arith.addi %q, %c1 : i64
    %lt = arith.cmpi slt, %q, %q1 : i64
    affine.store %lt, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @opaque_divsi_self_relation_still_folds
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[T:.+]] = arith.constant true
// CHECK:         affine.store %[[T]]

// -----

// Positive: a deep (>16) pure `addi` chain still folds without an arbitrary
// recursion depth cutoff.
func.func @deep_addi_chain_still_folds(%out: memref<10xi1>) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  affine.parallel (%i) = (0) to (10) {
    %a0 = arith.index_cast %i : index to i64
    %a1 = arith.addi %a0, %c1 : i64
    %a2 = arith.addi %a1, %c1 : i64
    %a3 = arith.addi %a2, %c1 : i64
    %a4 = arith.addi %a3, %c1 : i64
    %a5 = arith.addi %a4, %c1 : i64
    %a6 = arith.addi %a5, %c1 : i64
    %a7 = arith.addi %a6, %c1 : i64
    %a8 = arith.addi %a7, %c1 : i64
    %a9 = arith.addi %a8, %c1 : i64
    %a10 = arith.addi %a9, %c1 : i64
    %a11 = arith.addi %a10, %c1 : i64
    %a12 = arith.addi %a11, %c1 : i64
    %a13 = arith.addi %a12, %c1 : i64
    %a14 = arith.addi %a13, %c1 : i64
    %a15 = arith.addi %a14, %c1 : i64
    %a16 = arith.addi %a15, %c1 : i64
    %a17 = arith.addi %a16, %c1 : i64
    %a18 = arith.addi %a17, %c1 : i64
    %ok = arith.cmpi sge, %a18, %c0 : i64
    affine.store %ok, %out[%i] : memref<10xi1>
  }
  return
}

// CHECK-LABEL: func.func @deep_addi_chain_still_folds
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[T:.+]] = arith.constant true
// CHECK:         affine.store %[[T]]

// -----

// Positive: provably non-negative inputs and positive divisors still fold for
// `remsi`, `divsi`, `divui`, `remui`, `shrui`, `extui`, `index_castui`, and
// lowered Euclidean floordiv `select`.
func.func @nonneg_ops_still_fold(%out: memref<10x8xi1>) {
  %c0 = arith.constant 0 : i64
  %cm1 = arith.constant -1 : i64
  %c1 = arith.constant 1 : i64
  %c4 = arith.constant 4 : i64
  %c10 = arith.constant 10 : i64
  %c10_idx = arith.constant 10 : index
  affine.parallel (%i) = (0) to (10) {
    %ii = arith.index_cast %i : index to i64
    %ii32 = arith.index_cast %i : index to i32

    %rs = arith.remsi %ii, %c4 : i64
    %f0 = arith.cmpi ult, %rs, %c4 : i64
    affine.store %f0, %out[%i, 0] : memref<10x8xi1>

    %ds = arith.divsi %ii, %c4 : i64
    %f1 = arith.cmpi slt, %ds, %c4 : i64
    affine.store %f1, %out[%i, 1] : memref<10x8xi1>

    %du = arith.divui %ii, %c4 : i64
    %f2 = arith.cmpi slt, %du, %c4 : i64
    affine.store %f2, %out[%i, 2] : memref<10x8xi1>

    %ru = arith.remui %ii, %c4 : i64
    %f3 = arith.cmpi ult, %ru, %c4 : i64
    affine.store %f3, %out[%i, 3] : memref<10x8xi1>

    %su = arith.shrui %ii, %c1 : i64
    %f4 = arith.cmpi slt, %su, %c10 : i64
    affine.store %f4, %out[%i, 4] : memref<10x8xi1>

    %eu = arith.extui %ii32 : i32 to i64
    %f5 = arith.cmpi slt, %eu, %c10 : i64
    affine.store %f5, %out[%i, 5] : memref<10x8xi1>

    %cu = arith.index_castui %ii32 : i32 to index
    %f6 = arith.cmpi slt, %cu, %c10_idx : index
    affine.store %f6, %out[%i, 6] : memref<10x8xi1>

    %neg = arith.cmpi slt, %ii, %c0 : i64
    %inv = arith.subi %cm1, %ii : i64
    %num = arith.select %neg, %inv, %ii : i64
    %q0 = arith.divsi %num, %c4 : i64
    %qneg = arith.subi %cm1, %q0 : i64
    %q = arith.select %neg, %qneg, %q0 : i64
    %f7 = arith.cmpi slt, %q, %c4 : i64
    affine.store %f7, %out[%i, 7] : memref<10x8xi1>
  }
  return
}

// CHECK-LABEL: func.func @nonneg_ops_still_fold
// CHECK-NOT:     arith.cmpi
// CHECK:         %[[T:.+]] = arith.constant true
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
// CHECK:         affine.store %[[T]]
