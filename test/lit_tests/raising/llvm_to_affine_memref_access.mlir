// RUN: enzymexlamlir-opt --llvm-to-affine-access --split-input-file %s | FileCheck %s

// Equal-alloc-size byte-array GEP (`!llvm.array<8 x i8>` for `f64`) folds into
// a 1-D `memref.load` index instead of remaining on `pointer2memref(gep)`.
func.func @gep_array_i8_load(%p: !llvm.ptr, %idx: i64) -> f64 {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  %v = memref.load %m[%c0] : memref<?xf64>
  return %v : f64
}

// CHECK-LABEL: func.func @gep_array_i8_load(%arg0: !llvm.ptr, %arg1: i64) -> f64
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         %[[V:.+]] = memref.load %[[M]][%[[IDX]]] : memref<?xf64>
// CHECK:         return %[[V]] : f64

// -----

// Equal-alloc-size byte-array GEP folds into a 1-D `memref.store` index.
func.func @gep_array_i8_store(%p: !llvm.ptr, %idx: i64, %v: f64) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  memref.store %v, %m[%c0] : memref<?xf64>
  return
}

// CHECK-LABEL: func.func @gep_array_i8_store(%arg0: !llvm.ptr, %arg1: i64, %arg2: f64)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.store %arg2, %[[M]][%[[IDX]]] : memref<?xf64>

// -----

// Complex elements (`complex<f64>`, alloc size 16) match `!llvm.array<16 x i8>`.
func.func @gep_array_i8_complex_store(%p: !llvm.ptr, %idx: i64, %v: complex<f64>) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<16 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xcomplex<f64>>
  memref.store %v, %m[%c0] : memref<?xcomplex<f64>>
  return
}

// CHECK-LABEL: func.func @gep_array_i8_complex_store(%arg0: !llvm.ptr, %arg1: i64, %arg2: complex<f64>)
// CHECK-NOT:     llvm.getelementptr
// CHECK:         %[[IDX:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xcomplex<f64>>
// CHECK:         memref.store %arg2, %[[M]][%[[IDX]]] : memref<?xcomplex<f64>>

// -----

// Mismatched GEP element size (`!llvm.array<4 x i8>` vs `f64`) must not fold.
func.func @gep_mismatched_size_not_folded(%p: !llvm.ptr, %idx: i64, %v: f64) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
  memref.store %v, %m[%c0] : memref<?xf64>
  return
}

// CHECK-LABEL: func.func @gep_mismatched_size_not_folded
// CHECK:         %[[G:.+]] = llvm.getelementptr inbounds %arg0[%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<4 x i8>
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         memref.store %arg2, %[[M]][%c0] : memref<?xf64>

// -----

// `i24` has store size 3 bytes but alloc size 4 bytes; `!llvm.array<3 x i8>`
// has alloc size 3 bytes and must not fold into `memref<?xi24>`.
func.func @gep_alloc_size_mismatch_not_folded(%p: !llvm.ptr, %idx: i64, %v: i24) {
  %c0 = arith.constant 0 : index
  %g = llvm.getelementptr inbounds %p[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i8>
  %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xi24>
  memref.store %v, %m[%c0] : memref<?xi24>
  return
}

// CHECK-LABEL: func.func @gep_alloc_size_mismatch_not_folded
// CHECK:         %[[G:.+]] = llvm.getelementptr inbounds %arg0[%arg1] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<3 x i8>
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%[[G]]) : (!llvm.ptr) -> memref<?xi24>
// CHECK:         memref.store %arg2, %[[M]][%c0] : memref<?xi24>

// -----

// `MemrefAccessAffineApply` simplifies the affine part of a `memref.store`
// index even when combined with a non-affine offset, including after GEP
// folding through `!llvm.array<8 x i8>`.
func.func @store_affine_apply_mixed(%p: !llvm.ptr, %dyn: memref<4x16xi64>, %v: f64) {
  %c16_i64 = arith.constant 16 : i64
  %c1_i64 = arith.constant 1 : i64
  affine.parallel (%bx, %tx) = (0, 0) to (4, 16) {
    %dyn_off = affine.load %dyn[%bx, %tx] : memref<4x16xi64>
    %bx64 = arith.index_cast %bx : index to i64
    %tx64 = arith.index_cast %tx : index to i64
    %mul = arith.muli %bx64, %c16_i64 : i64
    %lin = arith.addi %mul, %tx64 : i64
    %lin1 = arith.addi %lin, %c1_i64 : i64
    %tot = arith.addi %lin1, %dyn_off : i64
    %g = llvm.getelementptr inbounds %p[%tot] : (!llvm.ptr, i64) -> !llvm.ptr, !llvm.array<8 x i8>
    %m = "enzymexla.pointer2memref"(%g) : (!llvm.ptr) -> memref<?xf64>
    %c0 = arith.constant 0 : index
    memref.store %v, %m[%c0] : memref<?xf64>
  }
  return
}

// CHECK:       #map = affine_map<(d0, d1) -> (d0 + d1 * 16 + 1)>
// CHECK-LABEL: func.func @store_affine_apply_mixed
// CHECK-NOT:     llvm.getelementptr
// CHECK:         affine.parallel (%[[BX:.+]], %[[TX:.+]]) = (0, 0) to (4, 16)
// CHECK:           %[[DYN:.+]] = affine.load %arg1[%[[BX]], %[[TX]]]
// CHECK:           %[[DYN_IDX:.+]] = arith.index_cast %[[DYN]] : i64 to index
// CHECK:           %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:           %[[AFF:.+]] = affine.apply #map(%[[TX]], %[[BX]])
// CHECK:           %[[SUM:.+]] = arith.addi %[[AFF]], %[[DYN_IDX]] : index
// CHECK:           memref.store %arg2, %[[M]][%[[SUM]]] : memref<?xf64>

// -----

// `dim * sym` on a `memref.store` still folds into `affine.apply`.
func.func @store_affine_apply_dim_times_sym(%p: !llvm.ptr, %stride: i64, %v: f64) {
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  affine.for %i = 0 to 8 {
    %i64 = arith.index_cast %i : index to i64
    %off = arith.muli %i64, %stride : i64
    %idx = arith.index_cast %off : i64 to index
    memref.store %v, %m[%idx] : memref<?xf64>
  }
  return
}

// CHECK:       #map = affine_map<(d0)[s0] -> (d0 * s0)>
// CHECK-LABEL: func.func @store_affine_apply_dim_times_sym
// CHECK:         %[[S:.+]] = arith.index_cast %arg1 : i64 to index
// CHECK:         affine.for %[[I:.+]] = 0 to 8
// CHECK:           %[[APP:.+]] = affine.apply #map(%[[I]])[%[[S]]]
// CHECK:           memref.store %arg2, %{{.+}}[%[[APP]]] : memref<?xf64>

// -----

// An opaque symbol index inside a branch (`muli(%n, %n)`) is not hoisted out
// of the branch to form an identity `affine.apply`.
func.func @store_opaque_symbol_not_hoisted(%p: !llvm.ptr, %n: i32, %c: i1) {
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xi32>
  scf.if %c {
  } else {
    %sq = arith.muli %n, %n : i32
    %si = arith.index_cast %sq : i32 to index
    memref.store %sq, %m[%si] : memref<?xi32>
  }
  return
}

// CHECK-LABEL: func.func @store_opaque_symbol_not_hoisted
// CHECK:         scf.if %arg2 {
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[SQ:.+]] = arith.muli %arg1, %arg1 : i32
// CHECK-NEXT:      %[[SI:.+]] = arith.index_cast %[[SQ]] : i32 to index
// CHECK-NEXT:      memref.store %[[SQ]], %{{.+}}[%[[SI]]] : memref<?xi32>
// CHECK-NEXT:    }

// -----

// Invalid affine divisors (`divsi` by 0) and out-of-range shifts (`shrui` 63)
// must be rejected by `isValidIndex` without crashing or emitting `floordiv 0`.
func.func @load_invalid_div_zero_and_shr63(%p: !llvm.ptr) -> f64 {
  %c0_i64 = arith.constant 0 : i64
  %c63_i64 = arith.constant 63 : i64
  %cst = arith.constant 0.0 : f64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  %res = affine.for %i = 0 to 16 iter_args(%acc = %cst) -> (f64) {
    %iv = arith.index_cast %i : index to i64
    %d0 = arith.divsi %iv, %c0_i64 : i64
    %d0i = arith.index_cast %d0 : i64 to index
    %v0 = memref.load %m[%d0i] : memref<?xf64>
    %s63 = arith.shrui %iv, %c63_i64 : i64
    %s63i = arith.index_cast %s63 : i64 to index
    %v1 = memref.load %m[%s63i] : memref<?xf64>
    %sum = arith.addf %v0, %v1 : f64
    %next = arith.addf %acc, %sum : f64
    affine.yield %next : f64
  }
  return %res : f64
}

// CHECK-LABEL: func.func @load_invalid_div_zero_and_shr63
// CHECK-NOT:     floordiv 0
// CHECK:         arith.divsi %{{.+}}, %c0_i64 : i64
// CHECK:         memref.load
// CHECK:         arith.shrui %{{.+}}, %c63_i64 : i64
// CHECK:         memref.load
