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

// Nearest-first assume collection: >64 unrelated earlier assumes in the same
// block must NOT cause the nearest relevant assume to be dropped.
func.func @many_earlier_assumes_nearest_wins(%k: i64, %u: i64) -> (index, index) {
  %c0_i64 = arith.constant 0 : i64
  %c4_i64 = arith.constant 4 : i64
  %c1188_i64 = arith.constant 1188 : i64
  %c54 = arith.constant 54 : index
  %c22 = arith.constant 22 : index
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %c3 = arith.constant 3 : i64
  %c5 = arith.constant 5 : i64
  %c6 = arith.constant 6 : i64
  %c7 = arith.constant 7 : i64
  %c8 = arith.constant 8 : i64
  %c9 = arith.constant 9 : i64
  %c10 = arith.constant 10 : i64
  %c11 = arith.constant 11 : i64
  %c12 = arith.constant 12 : i64
  %c13 = arith.constant 13 : i64
  %c14 = arith.constant 14 : i64
  %c15 = arith.constant 15 : i64
  %c16 = arith.constant 16 : i64
  %c17 = arith.constant 17 : i64
  %c18 = arith.constant 18 : i64
  %c19 = arith.constant 19 : i64
  %c20 = arith.constant 20 : i64
  %c21 = arith.constant 21 : i64
  %c23 = arith.constant 23 : i64
  %c24 = arith.constant 24 : i64
  %c25 = arith.constant 25 : i64
  %c26 = arith.constant 26 : i64
  %c27 = arith.constant 27 : i64
  %c28 = arith.constant 28 : i64
  %c29 = arith.constant 29 : i64
  %c30 = arith.constant 30 : i64
  %c31 = arith.constant 31 : i64
  %c32 = arith.constant 32 : i64
  %c33 = arith.constant 33 : i64
  %c34 = arith.constant 34 : i64
  %c35 = arith.constant 35 : i64
  %c36 = arith.constant 36 : i64
  %c37 = arith.constant 37 : i64
  %c38 = arith.constant 38 : i64
  %c39 = arith.constant 39 : i64
  %c40 = arith.constant 40 : i64
  %c41 = arith.constant 41 : i64
  %c42 = arith.constant 42 : i64
  %c43 = arith.constant 43 : i64
  %c44 = arith.constant 44 : i64
  %c45 = arith.constant 45 : i64
  %c46 = arith.constant 46 : i64
  %c47 = arith.constant 47 : i64
  %c48 = arith.constant 48 : i64
  %c49 = arith.constant 49 : i64
  %c50 = arith.constant 50 : i64
  %c51 = arith.constant 51 : i64
  %c52 = arith.constant 52 : i64
  %c53 = arith.constant 53 : i64
  %c55 = arith.constant 55 : i64
  %c56 = arith.constant 56 : i64
  %c57 = arith.constant 57 : i64
  %c58 = arith.constant 58 : i64
  %c59 = arith.constant 59 : i64
  %c60 = arith.constant 60 : i64
  %c61 = arith.constant 61 : i64
  %c62 = arith.constant 62 : i64
  %c63 = arith.constant 63 : i64
  %c64 = arith.constant 64 : i64
  %c65 = arith.constant 65 : i64
  %c66 = arith.constant 66 : i64
  %c67 = arith.constant 67 : i64
  %c68 = arith.constant 68 : i64
  %c69 = arith.constant 69 : i64
  %c70 = arith.constant 70 : i64
  %p1 = arith.cmpi ne, %u, %c1 : i64
  llvm.intr.assume %p1 : i1
  %p2 = arith.cmpi ne, %u, %c2 : i64
  llvm.intr.assume %p2 : i1
  %p3 = arith.cmpi ne, %u, %c3 : i64
  llvm.intr.assume %p3 : i1
  %p5 = arith.cmpi ne, %u, %c5 : i64
  llvm.intr.assume %p5 : i1
  %p6 = arith.cmpi ne, %u, %c6 : i64
  llvm.intr.assume %p6 : i1
  %p7 = arith.cmpi ne, %u, %c7 : i64
  llvm.intr.assume %p7 : i1
  %p8 = arith.cmpi ne, %u, %c8 : i64
  llvm.intr.assume %p8 : i1
  %p9 = arith.cmpi ne, %u, %c9 : i64
  llvm.intr.assume %p9 : i1
  %p10 = arith.cmpi ne, %u, %c10 : i64
  llvm.intr.assume %p10 : i1
  %p11 = arith.cmpi ne, %u, %c11 : i64
  llvm.intr.assume %p11 : i1
  %p12 = arith.cmpi ne, %u, %c12 : i64
  llvm.intr.assume %p12 : i1
  %p13 = arith.cmpi ne, %u, %c13 : i64
  llvm.intr.assume %p13 : i1
  %p14 = arith.cmpi ne, %u, %c14 : i64
  llvm.intr.assume %p14 : i1
  %p15 = arith.cmpi ne, %u, %c15 : i64
  llvm.intr.assume %p15 : i1
  %p16 = arith.cmpi ne, %u, %c16 : i64
  llvm.intr.assume %p16 : i1
  %p17 = arith.cmpi ne, %u, %c17 : i64
  llvm.intr.assume %p17 : i1
  %p18 = arith.cmpi ne, %u, %c18 : i64
  llvm.intr.assume %p18 : i1
  %p19 = arith.cmpi ne, %u, %c19 : i64
  llvm.intr.assume %p19 : i1
  %p20 = arith.cmpi ne, %u, %c20 : i64
  llvm.intr.assume %p20 : i1
  %p21 = arith.cmpi ne, %u, %c21 : i64
  llvm.intr.assume %p21 : i1
  %p23 = arith.cmpi ne, %u, %c23 : i64
  llvm.intr.assume %p23 : i1
  %p24 = arith.cmpi ne, %u, %c24 : i64
  llvm.intr.assume %p24 : i1
  %p25 = arith.cmpi ne, %u, %c25 : i64
  llvm.intr.assume %p25 : i1
  %p26 = arith.cmpi ne, %u, %c26 : i64
  llvm.intr.assume %p26 : i1
  %p27 = arith.cmpi ne, %u, %c27 : i64
  llvm.intr.assume %p27 : i1
  %p28 = arith.cmpi ne, %u, %c28 : i64
  llvm.intr.assume %p28 : i1
  %p29 = arith.cmpi ne, %u, %c29 : i64
  llvm.intr.assume %p29 : i1
  %p30 = arith.cmpi ne, %u, %c30 : i64
  llvm.intr.assume %p30 : i1
  %p31 = arith.cmpi ne, %u, %c31 : i64
  llvm.intr.assume %p31 : i1
  %p32 = arith.cmpi ne, %u, %c32 : i64
  llvm.intr.assume %p32 : i1
  %p33 = arith.cmpi ne, %u, %c33 : i64
  llvm.intr.assume %p33 : i1
  %p34 = arith.cmpi ne, %u, %c34 : i64
  llvm.intr.assume %p34 : i1
  %p35 = arith.cmpi ne, %u, %c35 : i64
  llvm.intr.assume %p35 : i1
  %p36 = arith.cmpi ne, %u, %c36 : i64
  llvm.intr.assume %p36 : i1
  %p37 = arith.cmpi ne, %u, %c37 : i64
  llvm.intr.assume %p37 : i1
  %p38 = arith.cmpi ne, %u, %c38 : i64
  llvm.intr.assume %p38 : i1
  %p39 = arith.cmpi ne, %u, %c39 : i64
  llvm.intr.assume %p39 : i1
  %p40 = arith.cmpi ne, %u, %c40 : i64
  llvm.intr.assume %p40 : i1
  %p41 = arith.cmpi ne, %u, %c41 : i64
  llvm.intr.assume %p41 : i1
  %p42 = arith.cmpi ne, %u, %c42 : i64
  llvm.intr.assume %p42 : i1
  %p43 = arith.cmpi ne, %u, %c43 : i64
  llvm.intr.assume %p43 : i1
  %p44 = arith.cmpi ne, %u, %c44 : i64
  llvm.intr.assume %p44 : i1
  %p45 = arith.cmpi ne, %u, %c45 : i64
  llvm.intr.assume %p45 : i1
  %p46 = arith.cmpi ne, %u, %c46 : i64
  llvm.intr.assume %p46 : i1
  %p47 = arith.cmpi ne, %u, %c47 : i64
  llvm.intr.assume %p47 : i1
  %p48 = arith.cmpi ne, %u, %c48 : i64
  llvm.intr.assume %p48 : i1
  %p49 = arith.cmpi ne, %u, %c49 : i64
  llvm.intr.assume %p49 : i1
  %p50 = arith.cmpi ne, %u, %c50 : i64
  llvm.intr.assume %p50 : i1
  %p51 = arith.cmpi ne, %u, %c51 : i64
  llvm.intr.assume %p51 : i1
  %p52 = arith.cmpi ne, %u, %c52 : i64
  llvm.intr.assume %p52 : i1
  %p53 = arith.cmpi ne, %u, %c53 : i64
  llvm.intr.assume %p53 : i1
  %p55 = arith.cmpi ne, %u, %c55 : i64
  llvm.intr.assume %p55 : i1
  %p56 = arith.cmpi ne, %u, %c56 : i64
  llvm.intr.assume %p56 : i1
  %p57 = arith.cmpi ne, %u, %c57 : i64
  llvm.intr.assume %p57 : i1
  %p58 = arith.cmpi ne, %u, %c58 : i64
  llvm.intr.assume %p58 : i1
  %p59 = arith.cmpi ne, %u, %c59 : i64
  llvm.intr.assume %p59 : i1
  %p60 = arith.cmpi ne, %u, %c60 : i64
  llvm.intr.assume %p60 : i1
  %p61 = arith.cmpi ne, %u, %c61 : i64
  llvm.intr.assume %p61 : i1
  %p62 = arith.cmpi ne, %u, %c62 : i64
  llvm.intr.assume %p62 : i1
  %p63 = arith.cmpi ne, %u, %c63 : i64
  llvm.intr.assume %p63 : i1
  %p64 = arith.cmpi ne, %u, %c64 : i64
  llvm.intr.assume %p64 : i1
  %p65 = arith.cmpi ne, %u, %c65 : i64
  llvm.intr.assume %p65 : i1
  %p66 = arith.cmpi ne, %u, %c66 : i64
  llvm.intr.assume %p66 : i1
  %p67 = arith.cmpi ne, %u, %c67 : i64
  llvm.intr.assume %p67 : i1
  %p68 = arith.cmpi ne, %u, %c68 : i64
  llvm.intr.assume %p68 : i1
  %p69 = arith.cmpi ne, %u, %c69 : i64
  llvm.intr.assume %p69 : i1
  %p70 = arith.cmpi ne, %u, %c70 : i64
  llvm.intr.assume %p70 : i1
  %ck = arith.cmpi ult, %k, %c4_i64 : i64
  llvm.intr.assume %ck : i1
  %koff = arith.muli %k, %c1188_i64 : i64
  %koff_idx = arith.index_cast %koff : i64 to index
  %r = arith.remui %koff_idx, %c54 : index
  %q0 = arith.divui %koff_idx, %c54 : index
  %lev = arith.divui %q0, %c22 : index
  return %r, %lev : index, index
}

// CHECK-LABEL: func.func @many_earlier_assumes_nearest_wins
// CHECK-SAME: (%[[K:.*]]: i64,
// CHECK-DAG: %[[C0:.*]] = arith.constant 0 : index
// CHECK-NOT: arith.divui
// CHECK-NOT: arith.remui
// CHECK: %[[KIDX:.*]] = arith.index_cast %[[K]] : i64 to index
// CHECK: return %[[C0]], %[[KIDX]] : index, index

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

// Negative: intermediate scaled term exceeding 32-bit portable `index` bounds
// (even when canceled by a large negative constant so finalRHi <= INT32_MAX)
// must NOT bypass `validateMaterializedSum` to emit an `affine.apply`.
func.func @portability_bypass_affine_apply_bails(%out: memref<6xindex>, %u: i64) {
  %c4_i64 = arith.constant 4 : i64
  %c1500 = arith.constant 1500 : index
  %cneg_i64 = arith.constant -3000000000 : i64
  %c54 = arith.constant 54 : index
  %cu = arith.cmpi ult, %u, %c4_i64 : i64
  llvm.intr.assume %cu : i1
  affine.parallel (%i) = (1000000) to (1000006) {
    %half = arith.muli %i, %c1500 : index
    %half64 = arith.index_cast %half : index to i64
    %prod = arith.addi %half64, %half64 : i64
    %shifted = arith.addi %prod, %cneg_i64 : i64
    %sidx = arith.index_cast %shifted : i64 to index
    %r = arith.remui %sidx, %c54 : index
    affine.store %r, %out[%i - 1000000] : memref<6xindex>
  }
  return
}

// CHECK-LABEL: func.func @portability_bypass_affine_apply_bails
// CHECK-NOT: affine.apply
// CHECK: arith.remui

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

// Negative: `scf.for unsigned` with `assume(sle(%ub, 10))` allows `%ub = -1`
// (unsigned 255), so `%i` is NOT bounded by 10. Use a dynamic step so
// `scf.for unsigned` is not converted to `affine.for`.
func.func @scf_for_unsigned_bails(%ub: i8, %step: i8, %out: memref<1xi8>) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c10 = arith.constant 10 : i8
  %cond = arith.cmpi sle, %ub, %c10 : i8
  llvm.intr.assume %cond : i1
  %scond = arith.cmpi sge, %step, %c1 : i8
  llvm.intr.assume %scond : i1
  scf.for unsigned %i = %c0 to %ub step %step : i8 {
    %q = arith.divui %i, %c10 : i8
    affine.store %q, %out[0] : memref<1xi8>
  }
  return
}

// CHECK-LABEL: func.func @scf_for_unsigned_bails
// CHECK: arith.divui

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
// CHECK:       %[[KMUL:.+]] = arith.muli %[[K0I]], %[[C22]] overflow<nuw> : index
// CHECK:       affine.yield %[[KMUL]] : index
// CHECK:     }
// CHECK:     %[[IDXI:.+]] = arith.index_cast %[[IDX]] : i64 to index
// CHECK:     %[[REM:.+]] = affine.apply #[[$MAP_MOD40]]()[%[[IDXI]]]
// CHECK:     return %[[RESK]], %[[REM]], %[[C1]] : index, index, index
