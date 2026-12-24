// RUN: enzymexlamlir-opt --llvm-to-affine-access --split-input-file %s | FileCheck %s

// `MemrefAccessAffineApply` simplifies the affine part of a `memref.store`
// index even when combined with a non-affine offset.
func.func @store_affine_apply_mixed(%p: !llvm.ptr, %dyn: memref<4x16xi64>, %v: f64) {
  %c16_i64 = arith.constant 16 : i64
  %c1_i64 = arith.constant 1 : i64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  affine.parallel (%bx, %tx) = (0, 0) to (4, 16) {
    %dyn_off = affine.load %dyn[%bx, %tx] : memref<4x16xi64>
    %bx64 = arith.index_cast %bx : index to i64
    %tx64 = arith.index_cast %tx : index to i64
    %mul = arith.muli %bx64, %c16_i64 : i64
    %lin = arith.addi %mul, %tx64 : i64
    %lin1 = arith.addi %lin, %c1_i64 : i64
    %tot = arith.addi %lin1, %dyn_off : i64
    %tot_idx = arith.index_cast %tot : i64 to index
    memref.store %v, %m[%tot_idx] : memref<?xf64>
  }
  return
}

// CHECK:       #map = affine_map<(d0, d1) -> (d0 + d1 * 16 + 1)>
// CHECK-LABEL: func.func @store_affine_apply_mixed
// CHECK:         %[[M:.+]] = "enzymexla.pointer2memref"(%arg0) : (!llvm.ptr) -> memref<?xf64>
// CHECK:         affine.parallel (%[[BX:.+]], %[[TX:.+]]) = (0, 0) to (4, 16)
// CHECK:           %[[DYN:.+]] = affine.load %arg1[%[[BX]], %[[TX]]]
// CHECK:           %[[DYN_IDX:.+]] = arith.index_cast %[[DYN]] : i64 to index
// CHECK:           %[[AFF:.+]] = affine.apply #map(%[[TX]], %[[BX]])
// CHECK:           %[[SUM:.+]] = arith.addi %[[AFF]], %[[DYN_IDX]] : index
// CHECK:           memref.store %arg2, %[[M]][%[[SUM]]] : memref<?xf64>

// -----

// `dim * sym` on a `memref.store` folds into `affine.apply`.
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

// Non-composable ops (non-disjoint `ori`, `extsi i1`) inside a branch must NOT
// be hoisted out of `scf.if` by `MemrefAccessAffineApply`.
func.func @store_non_composable_ops_in_if_not_hoisted(%p: !llvm.ptr, %n: i64, %b: i1, %c: i1, %v: f64) {
  %c1 = arith.constant 1 : i64
  %m = "enzymexla.pointer2memref"(%p) : (!llvm.ptr) -> memref<?xf64>
  scf.if %c {
    %o = arith.ori %n, %c1 : i64
    %oi = arith.index_cast %o : i64 to index
    memref.store %v, %m[%oi] : memref<?xf64>
    %e = arith.extsi %b : i1 to i64
    %ei = arith.index_cast %e : i64 to index
    memref.store %v, %m[%ei] : memref<?xf64>
  }
  return
}

// CHECK-LABEL: func.func @store_non_composable_ops_in_if_not_hoisted
// CHECK:         scf.if %arg3 {
// CHECK:           arith.ori %arg1, %c1_i64 : i64
// CHECK:           arith.extsi %arg2 : i1 to i64
// CHECK:         }
