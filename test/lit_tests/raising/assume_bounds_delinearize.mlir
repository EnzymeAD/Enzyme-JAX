// RUN: enzymexlamlir-opt %s --affine-cfg --canonicalize --cse --split-input-file | FileCheck %s

// Dominating llvm.intr.assume(ult(k - 1, 4)) lets AffineCFG delinearize
// (arg3 + index_cast((k - 1) * 1188)) over shape <4x22x54> with zero runtime
// division/remainder on k.
func.func @square_level_assumed(%dst: memref<4x22x54xf64>,
                                %src: memref<4x22x54xf64>,
                                %kbuf: memref<1xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c1188_i64 = arith.constant 1188 : i64
  affine.parallel (%arg3) = (0) to (1188) {
    %k = affine.load %kbuf[0] : memref<1xi64>
    %k0 = arith.addi %k, %c-1_i64 : i64
    %cond = arith.cmpi ult, %k0, %c4_i64 : i64
    llvm.intr.assume %cond : i1
    %koff = arith.muli %k0, %c1188_i64 : i64
    %koff_idx = arith.index_cast %koff : i64 to index
    %flat = arith.addi %arg3, %koff_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<4x22x54xf64>
    %sq = arith.mulf %v, %v : f64
    memref.store %sq, %dst[%lev, %j, %i] : memref<4x22x54xf64>
  }
  return
}

// CHECK-LABEL: func.func @square_level_assumed
// CHECK-SAME: (%[[DST:.*]]: memref<4x22x54xf64>, %[[SRC:.*]]: memref<4x22x54xf64>, %[[KBUF:.*]]: memref<1xi64>)
// CHECK-DAG: %[[CM1:.*]] = arith.constant -1 : i64
// CHECK: affine.parallel (%[[J:.*]], %[[I:.*]]) = (0, 0) to (22, 54)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: %[[K:.*]] = affine.load %[[KBUF]][0]
// CHECK: %[[K0:.*]] = arith.addi %[[K]], %[[CM1]] : i64
// CHECK: %[[KIDX:.*]] = arith.index_cast %[[K0]] : i64 to index
// CHECK: memref.load %[[SRC]][%[[KIDX]], %[[J]], %[[I]]]
// CHECK: memref.store %{{.*}}, %[[DST]][%[[KIDX]], %[[J]], %[[I]]]

// -----

// Yin-Yang halo-fill shape with reassociated -1 inside affine.apply:
// assume(ult(di - 1, 54)) and assume(ult(dj - 1, 22)) prove di in [1, 54] and
// dj - 1 in [0, 21], eliminating all divui/remui and leaving %k untouched.
#map_m1 = affine_map<(d0) -> (d0 * 1188 - 1)>
func.func @halo_fill_assumed(%src: memref<8x22x54xf64>,
                             %out: memref<8x100xf64>,
                             %di_buf: memref<100xi64>,
                             %dj_buf: memref<100xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c54_i64 = arith.constant 54 : i64
  %c22_i64 = arith.constant 22 : i64
  affine.parallel (%k, %n) = (0, 0) to (8, 100) {
    %di = affine.load %di_buf[%n] : memref<100xi64>
    %dj = affine.load %dj_buf[%n] : memref<100xi64>
    %di0 = arith.addi %di, %c-1_i64 : i64
    %c_di = arith.cmpi ult, %di0, %c54_i64 : i64
    llvm.intr.assume %c_di : i1
    %dj0 = arith.addi %dj, %c-1_i64 : i64
    %c_dj = arith.cmpi ult, %dj0, %c22_i64 : i64
    llvm.intr.assume %c_dj : i1
    %dj_off = arith.muli %dj0, %c54_i64 : i64
    %dj_off_idx = arith.index_cast %dj_off : i64 to index
    %di_idx = arith.index_cast %di : i64 to index
    %k_off = affine.apply #map_m1(%k)
    %s0 = arith.addi %k_off, %di_idx : index
    %flat = arith.addi %s0, %dj_off_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<8x22x54xf64>
    affine.store %v, %out[%k, %n] : memref<8x100xf64>
  }
  return
}

// CHECK-LABEL: func.func @halo_fill_assumed
// CHECK-SAME: (%[[SRC:.*]]: memref<8x22x54xf64>, %[[OUT:.*]]: memref<8x100xf64>,
// CHECK: affine.parallel (%[[K:.*]], %[[N:.*]]) = (0, 0) to (8, 100)
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: memref.load %[[SRC]][%[[K]], %{{.*}}, %{{.*}}]

// -----

// Without a dominating assume, k - 1 could wrap 64-bit multiplication by 1188,
// so divui/remui must NOT be simplified away.
func.func @square_level_unassumed_bails(%dst: memref<4x22x54xf64>,
                                        %src: memref<4x22x54xf64>,
                                        %kbuf: memref<1xi64>) {
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c-1_i64 = arith.constant -1 : i64
  %c1188_i64 = arith.constant 1188 : i64
  affine.parallel (%arg3) = (0) to (1188) {
    %k = affine.load %kbuf[0] : memref<1xi64>
    %k0 = arith.addi %k, %c-1_i64 : i64
    %koff = arith.muli %k0, %c1188_i64 : i64
    %koff_idx = arith.index_cast %koff : i64 to index
    %flat = arith.addi %arg3, %koff_idx : index
    %i = arith.remui %flat, %c54 : index
    %q0 = arith.divui %flat, %c54 : index
    %j = arith.remui %q0, %c22 : index
    %lev = arith.divui %q0, %c22 : index
    %v = memref.load %src[%lev, %j, %i] : memref<4x22x54xf64>
    memref.store %v, %dst[%lev, %j, %i] : memref<4x22x54xf64>
  }
  return
}

// CHECK-LABEL: func.func @square_level_unassumed_bails
// CHECK: arith.remui
// CHECK: arith.divui

// -----

// An llvm.intr.assume inside a conditional branch does NOT dominate uses after
// the scf.if, so divui/remui after the if must NOT use it.
func.func @non_dominating_assume_bails(%flag: i1, %k: i64) -> (index, index) {
  %c54 = arith.constant 54 : index
  %c4_i64 = arith.constant 4 : i64
  %c1188_i64 = arith.constant 1188 : i64
  scf.if %flag {
    %cond = arith.cmpi ult, %k, %c4_i64 : i64
    llvm.intr.assume %cond : i1
  }
  %koff = arith.muli %k, %c1188_i64 : i64
  %koff_idx = arith.index_cast %koff : i64 to index
  %r = arith.remui %koff_idx, %c54 : index
  %q = arith.divui %koff_idx, %c54 : index
  return %r, %q : index, index
}

// CHECK-LABEL: func.func @non_dominating_assume_bails
// CHECK: arith.remui
// CHECK: arith.divui

// -----

// Packed index decoded via divsi/remsi with per-dimension assumes
// (GESMExchange shape): assume(ult(remsi(x, 40), 40)) and
// assume(ult(divsi(x, 40), 30)) prove x in [0, 1200), so (x + 1200) / 1200 -> 1.
func.func @packed_divsi_remsi_assumed(%idx: i64) -> (index, index, index) {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %x = arith.addi %idx, %c-1_i64 : i64
  %ri = arith.remsi %x, %c40_i64 : i64
  %qj = arith.divsi %x, %c40_i64 : i64
  %ci = arith.cmpi ult, %ri, %c40_i64 : i64
  llvm.intr.assume %ci : i1
  %cj = arith.cmpi ult, %qj, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %idx, %c1199_i64 : i64
  %flat_idx = arith.index_cast %flat : i64 to index
  %d2 = arith.remui %flat_idx, %c40 : index
  %q1 = arith.divui %flat_idx, %c40 : index
  %d1 = arith.remui %q1, %c30 : index
  %d0 = arith.divui %q1, %c30 : index
  return %d0, %d1, %d2 : index, index, index
}

// CHECK-LABEL: func.func @packed_divsi_remsi_assumed
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: return %[[C1]], %{{.*}}, %{{.*}} : index, index, index

// -----

// Packed index decoded via LLVM-lowered `srem` (`sub(x, mul(divsi(x, 40), 40))`)
// with per-dimension assumes also proves `x in [0, 1200)`.
func.func @packed_sub_mul_assumed(%idx: i64) -> (index, index, index) {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c-1_i64 = arith.constant -1 : i64
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %x = arith.addi %idx, %c-1_i64 : i64
  %qj = arith.divsi %x, %c40_i64 : i64
  %qmul = arith.muli %qj, %c40_i64 : i64
  %ri = arith.subi %x, %qmul : i64
  %ci = arith.cmpi ult, %ri, %c40_i64 : i64
  llvm.intr.assume %ci : i1
  %cj = arith.cmpi ult, %qj, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %idx, %c1199_i64 : i64
  %flat_idx = arith.index_cast %flat : i64 to index
  %d2 = arith.remui %flat_idx, %c40 : index
  %q1 = arith.divui %flat_idx, %c40 : index
  %d1 = arith.remui %q1, %c30 : index
  %d0 = arith.divui %q1, %c30 : index
  return %d0, %d1, %d2 : index, index, index
}

// CHECK-LABEL: func.func @packed_sub_mul_assumed
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: return %[[C1]], %{{.*}}, %{{.*}} : index, index, index

// -----

// An index packed with unsigned operations: assume(ult(divui(x, 40), 30)) alone
// has x in [0, 1200), which the signed division needs a remainder for.
func.func @packed_divui_assumed(%x: i64) -> index {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1200_i64 = arith.constant 1200 : i64
  %c1200 = arith.constant 1200 : index
  %q = arith.divui %x, %c40_i64 : i64
  %cq = arith.cmpi ult, %q, %c30_i64 : i64
  llvm.intr.assume %cq : i1
  %flat = arith.addi %x, %c1200_i64 : i64
  %fi = arith.index_cast %flat : i64 to index
  %d0 = arith.divui %fi, %c1200 : index
  return %d0 : index
}

// CHECK-LABEL: func.func @packed_divui_assumed
// CHECK: %[[C1:.*]] = arith.constant 1 : index
// CHECK: return %[[C1]] : index

// -----

// `k - 1` written as a subtraction, as it is before LLVM's instcombine:
// assume(ult(k - 1, 4)) has k in [1, 4].
func.func @sub_form_assumed(%k: i64) -> index {
  %c1_i64 = arith.constant 1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c5 = arith.constant 5 : index
  %k0 = arith.subi %k, %c1_i64 : i64
  %cond = arith.cmpi ult, %k0, %c4_i64 : i64
  llvm.intr.assume %cond : i1
  %ki = arith.index_cast %k : i64 to index
  %q = arith.divui %ki, %c5 : index
  return %q : index
}

// CHECK-LABEL: func.func @sub_form_assumed
// CHECK: %[[C0:.*]] = arith.constant 0 : index
// CHECK: return %[[C0]] : index

// -----

// Conjunction assume via `arith.andi` + `arith.extsi` (`(1 <= sext(k)) &
// (sext(k) <= 4)` as emitted by Julia `Base.checkindex` for Int32 indices)
// propagates bounds back to the i32 operand and folds delinearization.
func.func @andi_extsi_i32_assumed(%k: i32) -> (index, index) {
  %c1_i64 = arith.constant 1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c-1_i32 = arith.constant -1 : i32
  %c1188_i64 = arith.constant 1188 : i64
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %k64 = arith.extsi %k : i32 to i64
  %c_lo = arith.cmpi sge, %k64, %c1_i64 : i64
  %c_hi = arith.cmpi sle, %k64, %c4_i64 : i64
  %cond = arith.andi %c_lo, %c_hi : i1
  llvm.intr.assume %cond : i1
  %k0_32 = arith.addi %k, %c-1_i32 : i32
  %k0_64 = arith.extsi %k0_32 : i32 to i64
  %koff = arith.muli %k0_64, %c1188_i64 : i64
  %koff_idx = arith.index_castui %koff : i64 to index
  %r = arith.remui %koff_idx, %c54 : index
  %q0 = arith.divui %koff_idx, %c54 : index
  %lev = arith.divui %q0, %c22 : index
  return %r, %lev : index, index
}

// CHECK-LABEL: func.func @andi_extsi_i32_assumed
// CHECK-SAME: (%[[K:.*]]: i32)
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-DAG: %[[CM1:.*]] = arith.constant -1 : i32
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: %[[K0:.*]] = arith.addi %[[K]], %[[CM1]] : i32
// CHECK: %[[K0_IDX:.*]] = arith.index_cast %[[K0]] : i32 to index
// CHECK: return %[[C0]], %[[K0_IDX]] : index, index

// -----

// Compile-time guard: a 32-deep add-doubling DAG must terminate quickly via
// the visit budget without exponential traversal.
func.func @add_doubling_dag_budget(%x0: i64) -> i64 {
  %c2 = arith.constant 2 : i64
  %c54 = arith.constant 54 : i64
  %cond = arith.cmpi ult, %x0, %c2 : i64
  llvm.intr.assume %cond : i1
  %x1 = arith.addi %x0, %x0 : i64
  %x2 = arith.addi %x1, %x1 : i64
  %x3 = arith.addi %x2, %x2 : i64
  %x4 = arith.addi %x3, %x3 : i64
  %x5 = arith.addi %x4, %x4 : i64
  %x6 = arith.addi %x5, %x5 : i64
  %x7 = arith.addi %x6, %x6 : i64
  %x8 = arith.addi %x7, %x7 : i64
  %x9 = arith.addi %x8, %x8 : i64
  %x10 = arith.addi %x9, %x9 : i64
  %x11 = arith.addi %x10, %x10 : i64
  %x12 = arith.addi %x11, %x11 : i64
  %x13 = arith.addi %x12, %x12 : i64
  %x14 = arith.addi %x13, %x13 : i64
  %x15 = arith.addi %x14, %x14 : i64
  %x16 = arith.addi %x15, %x15 : i64
  %x17 = arith.addi %x16, %x16 : i64
  %x18 = arith.addi %x17, %x17 : i64
  %x19 = arith.addi %x18, %x18 : i64
  %x20 = arith.addi %x19, %x19 : i64
  %x21 = arith.addi %x20, %x20 : i64
  %x22 = arith.addi %x21, %x21 : i64
  %x23 = arith.addi %x22, %x22 : i64
  %x24 = arith.addi %x23, %x23 : i64
  %x25 = arith.addi %x24, %x24 : i64
  %x26 = arith.addi %x25, %x25 : i64
  %x27 = arith.addi %x26, %x26 : i64
  %x28 = arith.addi %x27, %x27 : i64
  %x29 = arith.addi %x28, %x28 : i64
  %x30 = arith.addi %x29, %x29 : i64
  %x31 = arith.addi %x30, %x30 : i64
  %x32 = arith.addi %x31, %x31 : i64
  %r = arith.remui %x32, %c54 : i64
  return %r : i64
}

// CHECK-LABEL: func.func @add_doubling_dag_budget
// CHECK: arith.remui

// -----

// Compile-time guard: a bound moves back from the value that an assumption
// compares through at most 32 values. `x0 - 40` below 4 would put `x0` in
// [40, 43], below 50; 40 subtractions away, `x0` has no bound.
func.func @assume_chain_depth(%x0: i64) -> i64 {
  %cm1 = arith.constant -1 : i64
  %c4 = arith.constant 4 : i64
  %c50 = arith.constant 50 : i64
  %x1 = arith.addi %x0, %cm1 : i64
  %x2 = arith.addi %x1, %cm1 : i64
  %x3 = arith.addi %x2, %cm1 : i64
  %x4 = arith.addi %x3, %cm1 : i64
  %x5 = arith.addi %x4, %cm1 : i64
  %x6 = arith.addi %x5, %cm1 : i64
  %x7 = arith.addi %x6, %cm1 : i64
  %x8 = arith.addi %x7, %cm1 : i64
  %x9 = arith.addi %x8, %cm1 : i64
  %x10 = arith.addi %x9, %cm1 : i64
  %x11 = arith.addi %x10, %cm1 : i64
  %x12 = arith.addi %x11, %cm1 : i64
  %x13 = arith.addi %x12, %cm1 : i64
  %x14 = arith.addi %x13, %cm1 : i64
  %x15 = arith.addi %x14, %cm1 : i64
  %x16 = arith.addi %x15, %cm1 : i64
  %x17 = arith.addi %x16, %cm1 : i64
  %x18 = arith.addi %x17, %cm1 : i64
  %x19 = arith.addi %x18, %cm1 : i64
  %x20 = arith.addi %x19, %cm1 : i64
  %x21 = arith.addi %x20, %cm1 : i64
  %x22 = arith.addi %x21, %cm1 : i64
  %x23 = arith.addi %x22, %cm1 : i64
  %x24 = arith.addi %x23, %cm1 : i64
  %x25 = arith.addi %x24, %cm1 : i64
  %x26 = arith.addi %x25, %cm1 : i64
  %x27 = arith.addi %x26, %cm1 : i64
  %x28 = arith.addi %x27, %cm1 : i64
  %x29 = arith.addi %x28, %cm1 : i64
  %x30 = arith.addi %x29, %cm1 : i64
  %x31 = arith.addi %x30, %cm1 : i64
  %x32 = arith.addi %x31, %cm1 : i64
  %x33 = arith.addi %x32, %cm1 : i64
  %x34 = arith.addi %x33, %cm1 : i64
  %x35 = arith.addi %x34, %cm1 : i64
  %x36 = arith.addi %x35, %cm1 : i64
  %x37 = arith.addi %x36, %cm1 : i64
  %x38 = arith.addi %x37, %cm1 : i64
  %x39 = arith.addi %x38, %cm1 : i64
  %x40 = arith.addi %x39, %cm1 : i64
  %ok = arith.cmpi ult, %x40, %c4 : i64
  llvm.intr.assume %ok : i1
  %r = arith.remui %x0, %c50 : i64
  return %r : i64
}

// CHECK-LABEL: func.func @assume_chain_depth
// CHECK-SAME: (%[[X0:.*]]: i64)
// CHECK: %[[R:.*]] = arith.remui %[[X0]], %{{.*}} : i64
// CHECK: return %[[R]] : i64

// -----

// Negative: a sum with a part beyond the 32 bits that `index` may have is not
// written in `index`, even where a constant brings the whole of it back: here
// %a, which is 3000000000 or more, in the remainder and in the quotient.
func.func @sum_beyond_index_range_bails(%a: i64, %z: i64) -> (index, index) {
  %c4 = arith.constant 4 : i64
  %c54_i64 = arith.constant 54 : i64
  %clo = arith.constant 3000000000 : i64
  %chi = arith.constant 3000000005 : i64
  %cneg = arith.constant -3000000000 : i64
  %cneg54 = arith.constant -162000000000 : i64
  %c54 = arith.constant 54 : index
  %a_lo = arith.cmpi sge, %a, %clo : i64
  llvm.intr.assume %a_lo : i1
  %a_hi = arith.cmpi sle, %a, %chi : i64
  llvm.intr.assume %a_hi : i1
  %cz = arith.cmpi ult, %z, %c4 : i64
  llvm.intr.assume %cz : i1

  %t = arith.addi %a, %cneg : i64
  %zm = arith.muli %z, %c54_i64 : i64
  %u = arith.addi %t, %zm : i64
  %ui = arith.index_cast %u : i64 to index
  %r = arith.remui %ui, %c54 : index

  %am = arith.muli %a, %c54_i64 : i64
  %v = arith.addi %am, %cneg54 : i64
  %vi = arith.index_cast %v : i64 to index
  %q = arith.divui %vi, %c54 : index
  return %r, %q : index, index
}

// CHECK-LABEL: func.func @sum_beyond_index_range_bails
// CHECK-DAG: %[[C54:.*]] = arith.constant 54 : index
// CHECK-DAG: %[[R:.*]] = arith.remui %{{.*}}, %[[C54]] : index
// CHECK-DAG: %[[Q:.*]] = arith.divui %{{.*}}, %[[C54]] : index
// CHECK: return %[[R]], %[[Q]] : index, index

// -----

// Negative: one-sided signed assume on `index` (`sge %x, 2147483647`) must NOT
// fabricate a 32-bit upper bound on 64-bit `index`.
func.func @onesided_signed_index_assume_bails(%x: index) -> index {
  %cmax = arith.constant 2147483647 : index
  %c54 = arith.constant 54 : index
  %cond = arith.cmpi sge, %x, %cmax : index
  llvm.intr.assume %cond : i1
  %q = arith.divui %x, %c54 : index
  return %q : index
}

// CHECK-LABEL: func.func @onesided_signed_index_assume_bails
// CHECK-SAME: (%[[X:.*]]: index)
// CHECK-DAG: %[[C54:.*]] = arith.constant 54 : index
// CHECK: arith.divui %[[X]], %[[C54]] : index

// -----

// Negative: `divsi(x, 40) ult 30` without a matching non-negative `remsi`
// assume must NOT conclude `x >= 0` (since `divsi(-1, 40) == 0`).
func.func @divsi_without_remsi_bails(%x: i64) -> index {
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1200_i64 = arith.constant 1200 : i64
  %c1200 = arith.constant 1200 : index
  %q = arith.divsi %x, %c40_i64 : i64
  %cj = arith.cmpi ult, %q, %c30_i64 : i64
  llvm.intr.assume %cj : i1
  %flat = arith.addi %x, %c1200_i64 : i64
  %fi = arith.index_cast %flat : i64 to index
  %d0 = arith.divui %fi, %c1200 : index
  return %d0 : index
}

// CHECK-LABEL: func.func @divsi_without_remsi_bails
// CHECK: arith.divui

// -----

// Negative: contradictory assumes must bail cleanly without producing bogus
// folded constants.
func.func @contradictory_assumes_bail(%x: i64) -> i64 {
  %c10 = arith.constant 10 : i64
  %c2 = arith.constant 2 : i64
  %c5 = arith.constant 5 : i64
  %c_lo = arith.cmpi sge, %x, %c10 : i64
  %c_hi = arith.cmpi slt, %x, %c2 : i64
  llvm.intr.assume %c_lo : i1
  llvm.intr.assume %c_hi : i1
  %q = arith.divui %x, %c5 : i64
  return %q : i64
}

// CHECK-LABEL: func.func @contradictory_assumes_bail
// CHECK-SAME: (%[[X:.*]]: i64)
// CHECK-DAG: %[[C5:.*]] = arith.constant 5 : i64
// CHECK: arith.divui %[[X]], %[[C5]] : i64

// -----

// Non-pessimization: an unrelated assume must not cause `divui`/`remui` on a
// shifted loop IV `[54, 200)` to emit extra `addi`s without eliminating div/rem.
func.func @no_pessimize_shifted_iv(%unrelated: i64, %out_q: memref<200xindex>, %out_r: memref<200xindex>) {
  %c4_i64 = arith.constant 4 : i64
  %c54 = arith.constant 54 : index
  %cond = arith.cmpi ult, %unrelated, %c4_i64 : i64
  llvm.intr.assume %cond : i1
  affine.parallel (%y) = (54) to (200) {
    %q = arith.divui %y, %c54 : index
    %r = arith.remui %y, %c54 : index
    affine.store %q, %out_q[%y] : memref<200xindex>
    affine.store %r, %out_r[%y] : memref<200xindex>
  }
  return
}

// CHECK-LABEL: func.func @no_pessimize_shifted_iv
// CHECK-DAG: %[[C54:.*]] = arith.constant 54 : index
// CHECK: affine.parallel (%[[Y:.*]]) = (54) to (200)
// CHECK-NEXT: %[[Q:.*]] = arith.divui %[[Y]], %[[C54]] : index
// CHECK-NEXT: %[[R:.*]] = arith.remui %[[Y]], %[[C54]] : index

// -----

// Negative: a value that an affine.for carries is not its induction variable.
// The bounds of the loop say nothing of it, so its remainder stays.
func.func @carried_value_is_not_the_iv(%unrelated: i64, %init: index) -> index {
  %c4_i64 = arith.constant 4 : i64
  %c6 = arith.constant 6 : index
  %cond = arith.cmpi ult, %unrelated, %c4_i64 : i64
  llvm.intr.assume %cond : i1
  %res = affine.for %i = 0 to 4 iter_args(%acc = %init) -> index {
    %r = arith.remui %acc, %c6 : index
    %next = arith.addi %r, %i : index
    affine.yield %next : index
  }
  return %res : index
}

// CHECK-LABEL: func.func @carried_value_is_not_the_iv
// CHECK-DAG: %[[C6:.*]] = arith.constant 6 : index
// CHECK: affine.for %{{.*}} = 0 to 4 iter_args(%[[ACC:[^ ]+]] = %{{.*}})
// CHECK-NEXT: arith.remui %[[ACC]], %[[C6]] : index

// -----

// A zero extension keeps a value that is not negative, and only such a value:
// `k`, assumed below 4 unsigned, is the same in 64 bits; `m`, assumed below 4
// signed, may be negative and extend to a large value.
func.func @zero_extension(%k: i32, %m: i32) -> (i64, i64) {
  %c4 = arith.constant 4 : i32
  %c5 = arith.constant 5 : i64
  %ck = arith.cmpi ult, %k, %c4 : i32
  llvm.intr.assume %ck : i1
  %cm = arith.cmpi slt, %m, %c4 : i32
  llvm.intr.assume %cm : i1
  %ke = arith.extui %k : i32 to i64
  %me = arith.extui %m : i32 to i64
  %rk = arith.remui %ke, %c5 : i64
  %rm = arith.remui %me, %c5 : i64
  return %rk, %rm : i64, i64
}

// CHECK-LABEL: func.func @zero_extension
// CHECK-SAME: (%[[K:.*]]: i32, %[[M:.*]]: i32)
// CHECK-DAG: %[[C5:.*]] = arith.constant 5 : i64
// CHECK-DAG: %[[KE:.*]] = arith.extui %[[K]] : i32 to i64
// CHECK-DAG: %[[ME:.*]] = arith.extui %[[M]] : i32 to i64
// CHECK: %[[RM:.*]] = arith.remui %[[ME]], %[[C5]] : i64
// CHECK: return %[[KE]], %[[RM]] : i64, i64

// -----

// Byte-scaled signed division (`divsi(index_cast(muli(expr, 8)), 8)`) with
// canceling affine terms folds cleanly under dominating assumes, and constant
// stride shifts (`(idx + 1199) mod/div 40`) normalize to `(idx - 1) mod/div 40`.
func.func @divsi_byte_scale_and_stride_shift(%k_1: i64, %idx: i64) -> (index, index, index) {
  %c-1_i64 = arith.constant -1 : i64
  %c4_i64 = arith.constant 4 : i64
  %c8_i64 = arith.constant 8 : i64
  %c40_i64 = arith.constant 40 : i64
  %c30_i64 = arith.constant 30 : i64
  %c1188_i64 = arith.constant 1188 : i64
  %c1199_i64 = arith.constant 1199 : i64
  %c8 = arith.constant 8 : index
  %c40 = arith.constant 40 : index
  %c30 = arith.constant 30 : index
  %c16 = arith.constant 16 : index
  %c-16 = arith.constant -16 : index
  %c54 = arith.constant 54 : index

  %k0 = arith.addi %k_1, %c-1_i64 : i64
  %ck = arith.cmpi ult, %k0, %c4_i64 : i64
  llvm.intr.assume %ck : i1

  %p = arith.addi %idx, %c-1_i64 : i64
  %pq = arith.divsi %p, %c40_i64 : i64
  %pm = arith.muli %pq, %c40_i64 : i64
  %pr = arith.subi %p, %pm : i64
  %cpr = arith.cmpi ult, %pr, %c40_i64 : i64
  llvm.intr.assume %cpr : i1
  %cpq = arith.cmpi ult, %pq, %c30_i64 : i64
  llvm.intr.assume %cpq : i1

  // Canceling terms: (+16*a + (-16*a)) = 0, scaled by 8 bytes.
  %res_k = scf.execute_region -> index {
    %r = affine.for %a = 0 to 16 iter_args(%acc = %c8) -> index {
      %a16 = arith.muli %a, %c16 : index
      %am16 = arith.muli %a, %c-16 : index
      %sum_cancel = arith.addi %a16, %am16 : index
      %sum_i64 = arith.index_cast %sum_cancel : index to i64
      %k_mul = arith.muli %k0, %c1188_i64 : i64
      %tot = arith.addi %k_mul, %sum_i64 : i64
      %bytes = arith.muli %tot, %c8_i64 : i64
      %bidx = arith.index_cast %bytes : i64 to index
      %elem = arith.divsi %bidx, %c8 : index
      %elem_div = arith.divui %elem, %c54 : index
      affine.yield %elem_div : index
    }
    scf.yield %r : index
  }

  %s1 = arith.addi %idx, %c1199_i64 : i64
  %s1b = arith.muli %s1, %c8_i64 : i64
  %s1i = arith.index_cast %s1b : i64 to index
  %s1e = arith.divsi %s1i, %c8 : index
  %s1_rem = arith.remui %s1e, %c40 : index
  %s1_div = arith.divui %s1e, %c40 : index
  %s1_j = arith.remui %s1_div, %c30 : index
  %s1_k = arith.divui %s1_div, %c30 : index
  return %res_k, %s1_rem, %s1_k : index, index, index
}

// CHECK-DAG: #[[$MAP_MOD40:.+]] = affine_map<()[s0] -> (s0 - ((s0 - 1) floordiv 40) * 40 - 1)>
// CHECK-LABEL: func.func @divsi_byte_scale_and_stride_shift
// CHECK-SAME: (%[[K1:.*]]: i64, %[[IDX:.*]]: i64)
// CHECK-DAG: %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG: %[[C22:.+]] = arith.constant 22 : index
// CHECK-DAG: %[[CM1:.+]] = arith.constant -1 : i64
// CHECK-NOT: arith.divsi %{{.+}}, %c8 : index
// CHECK:     %[[K0:.+]] = arith.addi %[[K1]], %[[CM1]] : i64
// CHECK:     %[[RESK:.+]] = affine.for
// CHECK:       %[[K0I:.+]] = arith.index_cast %[[K0]] : i64 to index
// CHECK:       %[[KMUL:.+]] = arith.muli %[[K0I]], %[[C22]] : index
// CHECK:       affine.yield %[[KMUL]] : index
// CHECK:     }
// CHECK:     %[[IDXI:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:     %[[REM:.+]] = affine.apply #[[$MAP_MOD40]]()[%[[IDXI]]]
// CHECK:     return %[[RESK]], %[[REM]], %[[C1]] : index, index, index

// -----

// The other comparisons with a constant: sgt and slt bound %x, ule bounds %y.
func.func @strict_and_inclusive_predicates(%x: i64, %y: i64) -> (i64, i64) {
  %c-1 = arith.constant -1 : i64
  %c4 = arith.constant 4 : i64
  %c5 = arith.constant 5 : i64
  %x_lo = arith.cmpi sgt, %x, %c-1 : i64
  llvm.intr.assume %x_lo : i1
  %x_hi = arith.cmpi slt, %x, %c5 : i64
  llvm.intr.assume %x_hi : i1
  %y_hi = arith.cmpi ule, %y, %c4 : i64
  llvm.intr.assume %y_hi : i1
  %qx = arith.divui %x, %c5 : i64
  %qy = arith.divui %y, %c5 : i64
  return %qx, %qy : i64, i64
}

// CHECK-LABEL: func.func @strict_and_inclusive_predicates
// CHECK: %[[C0:.*]] = arith.constant 0 : i64
// CHECK: return %[[C0]], %[[C0]] : i64, i64

// -----

// A term goes to the quotient while the rest is still divided.
func.func @quotient_term_with_rest(%x: i64, %y: i64) -> i64 {
  %c4 = arith.constant 4 : i64
  %c54 = arith.constant 54 : i64
  %c100 = arith.constant 100 : i64
  %cx = arith.cmpi ult, %x, %c4 : i64
  llvm.intr.assume %cx : i1
  %cy = arith.cmpi ult, %y, %c100 : i64
  llvm.intr.assume %cy : i1
  %m = arith.muli %x, %c54 : i64
  %s = arith.addi %m, %y : i64
  %q = arith.divui %s, %c54 : i64
  return %q : i64
}

// CHECK-LABEL: func.func @quotient_term_with_rest
// CHECK-SAME: (%[[X:.*]]: i64, %[[Y:.*]]: i64)
// CHECK: %[[C54:.*]] = arith.constant 54 : i64
// CHECK: %[[REST:.*]] = arith.divui %[[Y]], %[[C54]] : i64
// CHECK: %[[Q:.*]] = arith.addi %[[X]], %[[REST]] : i64
// CHECK: return %[[Q]] : i64

// -----

// A subtraction in the dividend: with %a in [1, 4] and %b in [1, 5],
// `a * 32 - b` is `(a - 1) * 32 + (32 - b)`.
func.func @sub_in_dividend(%a: i64, %b: i64) -> (i64, i64) {
  %c-1 = arith.constant -1 : i64
  %c4 = arith.constant 4 : i64
  %c5 = arith.constant 5 : i64
  %c32 = arith.constant 32 : i64
  %a0 = arith.addi %a, %c-1 : i64
  %ca = arith.cmpi ult, %a0, %c4 : i64
  llvm.intr.assume %ca : i1
  %b0 = arith.addi %b, %c-1 : i64
  %cb = arith.cmpi ult, %b0, %c5 : i64
  llvm.intr.assume %cb : i1
  %m = arith.muli %a, %c32 : i64
  %s = arith.subi %m, %b : i64
  %q = arith.divui %s, %c32 : i64
  %r = arith.remui %s, %c32 : i64
  return %q, %r : i64, i64
}

// CHECK-LABEL: func.func @sub_in_dividend
// CHECK-SAME: (%[[A:.*]]: i64, %[[B:.*]]: i64)
// CHECK-DAG: %[[CM1:.*]] = arith.constant -1 : i64
// CHECK-DAG: %[[C32:.*]] = arith.constant 32 : i64
// CHECK: %[[A0:.*]] = arith.addi %[[A]], %[[CM1]] : i64
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: %[[R:.*]] = arith.subi %[[C32]], %[[B]] : i64
// CHECK: return %[[A0]], %[[R]] : i64, i64

// -----

// The range of a signed quotient and of a signed remainder of a dividend that
// is not negative, and that of an unsigned remainder of any dividend.
func.func @division_ranges(%x: i64, %y: i64) -> (i64, i64, i64) {
  %c30 = arith.constant 30 : i64
  %c40 = arith.constant 40 : i64
  %c1200 = arith.constant 1200 : i64
  %cx = arith.cmpi ult, %x, %c1200 : i64
  llvm.intr.assume %cx : i1
  %q = arith.divsi %x, %c40 : i64
  %r = arith.remsi %x, %c40 : i64
  %ru = arith.remui %y, %c40 : i64
  %a = arith.divui %q, %c30 : i64
  %b = arith.divui %r, %c40 : i64
  %c = arith.divui %ru, %c40 : i64
  return %a, %b, %c : i64, i64, i64
}

// CHECK-LABEL: func.func @division_ranges
// CHECK: %[[C0:.*]] = arith.constant 0 : i64
// CHECK: return %[[C0]], %[[C0]], %[[C0]] : i64, i64, i64

// -----

// The range of an affine.apply with a floordiv and with a mod, read through a
// cast. A floordiv rounds down, so that `[-5, 5] floordiv 4 + 1` may be
// negative.
func.func @affine_floordiv_mod_ranges(%x: index, %w: i64) -> (i64, i64, i64) {
  %c1200 = arith.constant 1200 : index
  %c-5 = arith.constant -5 : i64
  %c4 = arith.constant 4 : i64
  %c5 = arith.constant 5 : i64
  %c30 = arith.constant 30 : i64
  %c40 = arith.constant 40 : i64
  %cx = arith.cmpi ult, %x, %c1200 : index
  llvm.intr.assume %cx : i1
  %w_lo = arith.cmpi sge, %w, %c-5 : i64
  llvm.intr.assume %w_lo : i1
  %w_hi = arith.cmpi sle, %w, %c5 : i64
  llvm.intr.assume %w_hi : i1
  %wi = arith.index_cast %w : i64 to index
  %q = affine.apply affine_map<()[s0] -> (s0 floordiv 40)>()[%x]
  %r = affine.apply affine_map<()[s0] -> (s0 mod 40)>()[%x]
  %f = affine.apply affine_map<()[s0] -> (s0 floordiv 4 + 1)>()[%wi]
  %q64 = arith.index_cast %q : index to i64
  %r64 = arith.index_cast %r : index to i64
  %f64 = arith.index_cast %f : index to i64
  %a = arith.divui %q64, %c30 : i64
  %b = arith.divui %r64, %c40 : i64
  %c = arith.divui %f64, %c4 : i64
  return %a, %b, %c : i64, i64, i64
}

// CHECK-LABEL: func.func @affine_floordiv_mod_ranges
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : i64
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i64
// CHECK: %[[F:.*]] = affine.apply
// CHECK: %[[F64:.*]] = arith.index_cast %[[F]] : index to i64
// CHECK: %[[C:.*]] = arith.divui %[[F64]], %[[C4]] : i64
// CHECK: return %[[C0]], %[[C0]], %[[C]] : i64, i64, i64

// -----

// A term that is no affine dimension, here one computed from a load in the
// loop, leaves what is still divided an arith operation.
func.func @stride_shift_of_loaded_index(%out: memref<100xindex>,
                                        %idx_buf: memref<100xi64>) {
  %c-1_i64 = arith.constant -1 : i64
  %c1200_i64 = arith.constant 1200 : i64
  %c1199 = arith.constant 1199 : index
  %c40 = arith.constant 40 : index
  affine.parallel (%n) = (0) to (100) {
    %idx = affine.load %idx_buf[%n] : memref<100xi64>
    %x = arith.addi %idx, %c-1_i64 : i64
    %cx = arith.cmpi ult, %x, %c1200_i64 : i64
    llvm.intr.assume %cx : i1
    %idx_i = arith.index_cast %idx : i64 to index
    %flat = arith.addi %idx_i, %c1199 : index
    %r = arith.remui %flat, %c40 : index
    affine.store %r, %out[%n] : memref<100xindex>
  }
  return
}

// CHECK-LABEL: func.func @stride_shift_of_loaded_index
// CHECK-DAG: %[[CM1:.*]] = arith.constant -1 : index
// CHECK-DAG: %[[C40:.*]] = arith.constant 40 : index
// CHECK: %[[IDX:.*]] = affine.load
// CHECK: %[[IDXI:.*]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK: %[[SHIFTED:.*]] = arith.addi %[[IDXI]], %[[CM1]] : index
// CHECK: %[[R:.*]] = arith.remui %[[SHIFTED]], %[[C40]] : index
// CHECK: affine.store %[[R]]

// -----

// Negative: a type of more than 64 bits, a zero divisor and a negative divisor
// are not handled.
func.func @unsupported_divisions_bail(%w: i128, %x: i64) -> (i128, i64, i64) {
  %c4_i128 = arith.constant 4 : i128
  %c5_i128 = arith.constant 5 : i128
  %c0 = arith.constant 0 : i64
  %c4 = arith.constant 4 : i64
  %c8 = arith.constant 8 : i64
  %c-4 = arith.constant -4 : i64
  %cw = arith.cmpi ult, %w, %c4_i128 : i128
  llvm.intr.assume %cw : i1
  %cx = arith.cmpi ult, %x, %c4 : i64
  llvm.intr.assume %cx : i1
  %qw = arith.divui %w, %c5_i128 : i128
  %s = arith.addi %x, %c8 : i64
  %q0 = arith.divui %s, %c0 : i64
  %qn = arith.divsi %s, %c-4 : i64
  return %qw, %q0, %qn : i128, i64, i64
}

// CHECK-LABEL: func.func @unsupported_divisions_bail
// CHECK: %[[QW:.*]] = arith.divui %{{.*}}, %{{.*}} : i128
// CHECK: %[[Q0:.*]] = arith.divui %{{.*}}, %{{.*}} : i64
// CHECK: %[[QN:.*]] = arith.divsi %{{.*}}, %{{.*}} : i64
// CHECK: return %[[QW]], %[[Q0]], %[[QN]] : i128, i64, i64

// -----

// Negative: what an assumption does not say.
// - %a below 2^64 - 1 as unsigned may be negative.
// - `%b - 100` in [0, 49] as an i8 has %b in [100, 127] or in [-128, -107].
// - `%c /u 40` below 30 as signed may be a large unsigned quotient.
// - `%d - %q * 40` in [0, 39] says nothing of %d if %q may be negative.
func.func @unsaid_assumptions_bail(%a: i64, %b: i8, %c: i64, %d: i64,
                                   %q: i64) -> (i64, i8, i64, i64) {
  %c-1 = arith.constant -1 : i64
  %c30 = arith.constant 30 : i64
  %c40 = arith.constant 40 : i64
  %c100 = arith.constant 100 : i64
  %c1200 = arith.constant 1200 : i64
  %c-100_i8 = arith.constant -100 : i8
  %c50_i8 = arith.constant 50 : i8
  %c120_i8 = arith.constant 120 : i8

  %a_u = arith.cmpi ult, %a, %c-1 : i64
  llvm.intr.assume %a_u : i1
  %a_s = arith.cmpi slt, %a, %c100 : i64
  llvm.intr.assume %a_s : i1
  %qa = arith.divui %a, %c100 : i64

  %b0 = arith.addi %b, %c-100_i8 : i8
  %b0_u = arith.cmpi ult, %b0, %c50_i8 : i8
  llvm.intr.assume %b0_u : i1
  %b_s = arith.cmpi slt, %b, %c120_i8 : i8
  llvm.intr.assume %b_s : i1
  %qb = arith.divui %b, %c120_i8 : i8

  %cq = arith.divui %c, %c40 : i64
  %cq_s = arith.cmpi slt, %cq, %c30 : i64
  llvm.intr.assume %cq_s : i1
  %qc = arith.divui %c, %c1200 : i64

  %dm = arith.muli %q, %c40 : i64
  %dr = arith.subi %d, %dm : i64
  %dr_u = arith.cmpi ult, %dr, %c40 : i64
  llvm.intr.assume %dr_u : i1
  %q_s = arith.cmpi slt, %q, %c30 : i64
  llvm.intr.assume %q_s : i1
  %qd = arith.divui %d, %c1200 : i64
  return %qa, %qb, %qc, %qd : i64, i8, i64, i64
}

// CHECK-LABEL: func.func @unsaid_assumptions_bail
// CHECK-SAME: (%[[A:.*]]: i64, %[[B:.*]]: i8, %[[C:.*]]: i64, %[[D:.*]]: i64, %[[Q:.*]]: i64)
// CHECK-DAG: %[[C100:.*]] = arith.constant 100 : i64
// CHECK-DAG: %[[C120:.*]] = arith.constant 120 : i8
// CHECK-DAG: %[[C1200:.*]] = arith.constant 1200 : i64
// CHECK-DAG: %[[QA:.*]] = arith.divui %[[A]], %[[C100]] : i64
// CHECK-DAG: %[[QB:.*]] = arith.divui %[[B]], %[[C120]] : i8
// CHECK-DAG: %[[QC:.*]] = arith.divui %[[C]], %[[C1200]] : i64
// CHECK-DAG: %[[QD:.*]] = arith.divui %[[D]], %[[C1200]] : i64
// CHECK: return %[[QA]], %[[QB]], %[[QC]], %[[QD]] : i64, i8, i64, i64

// -----

// Negative: `divsi(x, 40)` in [0, 29] needs `remsi(x, 40)` itself not to be
// negative: not the remainder of another value (%a), not one by another
// divisor (%b), not one that is only bounded above (%c).
func.func @divsi_with_another_remsi_bails(%a: i64, %a2: i64, %b: i64,
                                          %c: i64) -> (i64, i64, i64) {
  %c30 = arith.constant 30 : i64
  %c40 = arith.constant 40 : i64
  %c1200 = arith.constant 1200 : i64

  %aq = arith.divsi %a, %c40 : i64
  %aq_u = arith.cmpi ult, %aq, %c30 : i64
  llvm.intr.assume %aq_u : i1
  %ar = arith.remsi %a2, %c40 : i64
  %ar_u = arith.cmpi ult, %ar, %c40 : i64
  llvm.intr.assume %ar_u : i1
  %qa = arith.divui %a, %c1200 : i64

  %bq = arith.divsi %b, %c40 : i64
  %bq_u = arith.cmpi ult, %bq, %c30 : i64
  llvm.intr.assume %bq_u : i1
  %br = arith.remsi %b, %c30 : i64
  %br_u = arith.cmpi ult, %br, %c30 : i64
  llvm.intr.assume %br_u : i1
  %qb = arith.divui %b, %c1200 : i64

  %cq = arith.divsi %c, %c40 : i64
  %cq_u = arith.cmpi ult, %cq, %c30 : i64
  llvm.intr.assume %cq_u : i1
  %cr = arith.remsi %c, %c40 : i64
  %cr_s = arith.cmpi slt, %cr, %c40 : i64
  llvm.intr.assume %cr_s : i1
  %qc = arith.divui %c, %c1200 : i64
  return %qa, %qb, %qc : i64, i64, i64
}

// CHECK-LABEL: func.func @divsi_with_another_remsi_bails
// CHECK-SAME: (%[[A:.*]]: i64, %[[A2:.*]]: i64, %[[B:.*]]: i64, %[[C:.*]]: i64)
// CHECK-DAG: %[[C1200:.*]] = arith.constant 1200 : i64
// CHECK-DAG: %[[QA:.*]] = arith.divui %[[A]], %[[C1200]] : i64
// CHECK-DAG: %[[QB:.*]] = arith.divui %[[B]], %[[C1200]] : i64
// CHECK-DAG: %[[QC:.*]] = arith.divui %[[C]], %[[C1200]] : i64
// CHECK: return %[[QA]], %[[QB]], %[[QC]] : i64, i64, i64

// -----

// Negative: a computation that may wrap or change sign has no range.
// - `%x * 10` as an i8, with %x up to 30, may be 300: below 100 as signed, it
//   may then be negative.
// - an index_castui of a %y that may be negative is a large value.
// - a remsi of a %z that may be negative may be negative.
func.func @wrapping_computations_bail(%x: i8, %y: i32,
                                      %z: i64) -> (i8, index, i64) {
  %c10_i8 = arith.constant 10 : i8
  %c31_i8 = arith.constant 31 : i8
  %c100_i8 = arith.constant 100 : i8
  %c-5_i32 = arith.constant -5 : i32
  %c5_i32 = arith.constant 5 : i32
  %c5 = arith.constant 5 : index
  %c16 = arith.constant 16 : index
  %c-5 = arith.constant -5 : i64
  %c5_i64 = arith.constant 5 : i64
  %c4 = arith.constant 4 : i64

  %x_u = arith.cmpi ult, %x, %c31_i8 : i8
  llvm.intr.assume %x_u : i1
  %v = arith.muli %x, %c10_i8 : i8
  %v_s = arith.cmpi slt, %v, %c100_i8 : i8
  llvm.intr.assume %v_s : i1
  %qx = arith.divui %v, %c10_i8 : i8

  %y_lo = arith.cmpi sge, %y, %c-5_i32 : i32
  llvm.intr.assume %y_lo : i1
  %y_hi = arith.cmpi sle, %y, %c5_i32 : i32
  llvm.intr.assume %y_hi : i1
  %yi = arith.index_castui %y : i32 to index
  %ys = arith.addi %yi, %c5 : index
  %qy = arith.divui %ys, %c16 : index

  %z_lo = arith.cmpi sge, %z, %c-5 : i64
  llvm.intr.assume %z_lo : i1
  %z_hi = arith.cmpi sle, %z, %c5_i64 : i64
  llvm.intr.assume %z_hi : i1
  %zr = arith.remsi %z, %c4 : i64
  %qz = arith.divui %zr, %c4 : i64
  return %qx, %qy, %qz : i8, index, i64
}

// CHECK-LABEL: func.func @wrapping_computations_bail
// CHECK-DAG: %[[C10:.*]] = arith.constant 10 : i8
// CHECK-DAG: %[[C16:.*]] = arith.constant 16 : index
// CHECK-DAG: %[[C4:.*]] = arith.constant 4 : i64
// CHECK-DAG: %[[V:.*]] = arith.muli %{{.*}}, %[[C10]] : i8
// CHECK-DAG: %[[QX:.*]] = arith.divui %[[V]], %[[C10]] : i8
// CHECK-DAG: %[[QY:.*]] = arith.divui %{{.*}}, %[[C16]] : index
// CHECK-DAG: %[[ZR:.*]] = arith.remsi %{{.*}}, %[[C4]] : i64
// CHECK-DAG: %[[QZ:.*]] = arith.divui %[[ZR]], %[[C4]] : i64
// CHECK: return %[[QX]], %[[QY]], %[[QZ]] : i8, index, i64

// -----

// Negative: within an affine.apply, `s0 * 4000000` is beyond the 32 bits that
// `index` may have, though the result is not.
func.func @affine_wrapping_subexpression_bails(%x: index) -> i64 {
  %c1200 = arith.constant 1200 : index
  %cbig = arith.constant 1700000000 : i64
  %cx = arith.cmpi ult, %x, %c1200 : index
  llvm.intr.assume %cx : i1
  %a = affine.apply affine_map<()[s0] -> ((s0 * 4000000) floordiv 3)>()[%x]
  %a64 = arith.index_cast %a : index to i64
  %q = arith.divui %a64, %cbig : i64
  return %q : i64
}

// CHECK-LABEL: func.func @affine_wrapping_subexpression_bails
// CHECK: %[[A:.*]] = affine.apply
// CHECK: %[[A64:.*]] = arith.index_cast %[[A]] : index to i64
// CHECK: %[[Q:.*]] = arith.divui %[[A64]], %{{.*}} : i64
// CHECK: return %[[Q]] : i64

// -----

// Negative: a term of type i32 in a sum of type i64 would need a cast that no
// index_cast is, in the quotient `%x + 1` and in the remainder of
// `%x * 55 + 55`. A dividend below the divisor needs no sum.
func.func @int_to_int_cast_bails(%x: i32) -> (i64, i64, i64) {
  %c1_i32 = arith.constant 1 : i32
  %c4_i32 = arith.constant 4 : i32
  %c54 = arith.constant 54 : index
  %c55 = arith.constant 55 : index
  %c54_i64 = arith.constant 54 : i64
  %c1000_i64 = arith.constant 1000 : i64
  %cx = arith.cmpi ult, %x, %c4_i32 : i32
  llvm.intr.assume %cx : i1
  %x1 = arith.addi %x, %c1_i32 : i32
  %xi = arith.index_cast %x1 : i32 to index
  %m = arith.muli %xi, %c54 : index
  %m64 = arith.index_cast %m : index to i64
  %q = arith.divui %m64, %c54_i64 : i64
  %n = arith.muli %xi, %c55 : index
  %n64 = arith.index_cast %n : index to i64
  %r = arith.remui %n64, %c54_i64 : i64
  %small = arith.remui %m64, %c1000_i64 : i64
  return %q, %r, %small : i64, i64, i64
}

// CHECK-LABEL: func.func @int_to_int_cast_bails
// CHECK-DAG: %[[C54:.*]] = arith.constant 54 : i64
// CHECK-DAG: %[[M64:.*]] = arith.index_cast %{{.*}} : index to i64
// CHECK-DAG: %[[Q:.*]] = arith.divui %[[M64]], %[[C54]] : i64
// CHECK-DAG: %[[R:.*]] = arith.remui %{{.*}}, %[[C54]] : i64
// CHECK: return %[[Q]], %[[R]], %[[M64]] : i64, i64, i64
