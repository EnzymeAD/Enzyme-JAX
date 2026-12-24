// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// Clamped face-flux store: delinearized memref.store whose index depends on
// affine.if #set(%k) splits in place into a void affine.if #set(%k), allowing
// MoveStoreToAffine to promote both branches to affine.store (while leaving
// the separate value-selecting affine.if #set1 intact).
#map = affine_map<(d0, d1) -> (d0 * 54 + d1)>
#set = affine_set<(d0) : (d0 - 2 >= 0)>
#set1 = affine_set<(d0) : (-d0 + 1 >= 0)>
module {
  func.func @clamped_face_flux_store(%arg0: memref<9x22x54xf64>, %arg1: memref<9x22x54xf64>) {
    %c22 = arith.constant 22 : index
    %c54 = arith.constant 54 : index
    %c11_i64 = arith.constant 11 : i64
    %c-1_i64 = arith.constant -1 : i64
    %c9_i64 = arith.constant 9 : i64
    %c1188_i64 = arith.constant 1188 : i64
    %cst = arith.constant 2.000000e+00 : f64
    affine.parallel (%arg2, %arg3) = (0, 0) to (22, 54) {
      %0 = affine.apply #map(%arg2, %arg3)
      affine.for %arg4 = 0 to 11 {
        %1 = arith.index_cast %arg4 : index to i64
        %2 = arith.subi %c11_i64, %1 : i64
        %3:3 = affine.if #set(%arg4) -> (i64, f64, f64) {
          %14 = affine.load %arg1[-%arg4 + 10, %arg2, %arg3] : memref<9x22x54xf64>
          %15 = affine.load %arg0[-%arg4 + 10, %arg2, %arg3] : memref<9x22x54xf64>
          affine.yield %2, %14, %15 : i64, f64, f64
        } else {
          %14 = affine.load %arg1[8, %arg2, %arg3] : memref<9x22x54xf64>
          %15 = affine.load %arg0[8, %arg2, %arg3] : memref<9x22x54xf64>
          affine.yield %c9_i64, %14, %15 : i64, f64, f64
        }
        %4 = arith.addi %3#0, %c-1_i64 : i64
        %5 = arith.muli %4, %c1188_i64 : i64
        %6 = arith.index_cast %5 : i64 to index
        %7 = arith.mulf %3#1, %cst : f64
        %8 = affine.if #set1(%arg4) -> f64 {
          affine.yield %3#2 : f64
        } else {
          affine.yield %7 : f64
        }
        %9 = arith.addi %0, %6 : index
        %10 = arith.remui %9, %c54 : index
        %11 = arith.divui %9, %c54 : index
        %12 = arith.remui %11, %c22 : index
        %13 = arith.divui %11, %c22 : index
        memref.store %8, %arg0[%13, %12, %10] : memref<9x22x54xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @clamped_face_flux_store(
// CHECK-NOT:     memref.store
// CHECK:         affine.if #set(%[[K:[^)]+]]) {
// CHECK:           affine.store %{{.+}}, %arg0[-%[[K]] + 10, %{{.+}}, %{{.+}}] : memref<9x22x54xf64>
// CHECK:         } else {
// CHECK:           affine.store %{{.+}}, %arg0[8, %{{.+}}, %{{.+}}] : memref<9x22x54xf64>
// CHECK:         }

// -----

// Yielded index computed by a pure op inside the conditional's branch is
// cloned into the split store's matching branch.
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @branch_local_pure_index(%out: memref<8xf64>, %val: f64) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        %sub = arith.subi %c7, %i : index
        affine.yield %sub : index
      } else {
        affine.yield %c1 : index
      }
      memref.store %val, %out[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @branch_local_pure_index(
// CHECK-NOT:     memref.store
// CHECK:         affine.if #set(%[[I:.+]]) {
// CHECK:           affine.store %arg1, %arg0[-%[[I]] + 7] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.store %arg1, %arg0[1] : memref<8xf64>
// CHECK:         }

// -----

// scf.if index with an intervening memory op: the store splits IN PLACE after
// the intervening load (never reordered above it).
module {
  func.func @scf_if_preserves_memory_order(%out: memref<8xf64>, %in: memref<8xf64>, %cond: i1) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %idx = scf.if %cond -> index {
        scf.yield %i : index
      } else {
        scf.yield %c0 : index
      }
      %v = affine.load %in[%i] : memref<8xf64>
      memref.store %v, %out[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @scf_if_preserves_memory_order(
// CHECK:         %[[V:.+]] = affine.load %arg1[%[[I:.+]]] : memref<8xf64>
// CHECK-NEXT:    scf.if %arg2 {
// CHECK-NEXT:      affine.store %[[V]], %arg0[%[[I]]] : memref<8xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %[[V]], %arg0[0] : memref<8xf64>
// CHECK-NEXT:    }

// -----

// Negative: impure branch-local op (memref.load) feeding the yielded index
// must not be cloned/duplicated.
module {
  func.func @impure_branch_yield_not_split(%out: memref<8xf64>, %idxs: memref<8xindex>, %cond: i1, %v: f64) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %idx = scf.if %cond -> index {
        %ld = memref.load %idxs[%i] : memref<8xindex>
        scf.yield %ld : index
      } else {
        scf.yield %c0 : index
      }
      memref.store %v, %out[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @impure_branch_yield_not_split(
// CHECK:         %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK:         memref.store %arg3, %arg0[%[[IDX]]] : memref<8xf64>

// -----

// Negative: store indices deriving from two independent conditionals must not
// split (prevents exponential duplication).
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @multiple_conditionals_not_split(%out: memref<8x8xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      affine.for %j = 0 to 8 {
        %ix = affine.if #set(%i) -> index {
          affine.yield %i : index
        } else {
          affine.yield %c0 : index
        }
        %jx = affine.if #set(%j) -> index {
          affine.yield %j : index
        } else {
          affine.yield %c0 : index
        }
        memref.store %v, %out[%ix, %jx] : memref<8x8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @multiple_conditionals_not_split(
// CHECK:         memref.store %arg1, %arg0[%{{.+}}, %{{.+}}] : memref<8x8xf64>

// -----

// Negative: index passing through a loop iter_arg must not be split on the
// conditional that produced the loop's initial value.
module {
  func.func @loop_iter_arg_not_split(%out: memref<16xf64>, %cond: i1, %n: index, %v: f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %init = scf.if %cond -> index {
      scf.yield %c0 : index
    } else {
      scf.yield %c2 : index
    }
    %res = scf.for %i = %c0 to %n step %c1 iter_args(%acc = %init) -> index {
      memref.store %v, %out[%acc] : memref<16xf64>
      %next = arith.addi %acc, %c1 : index
      scf.yield %next : index
    }
    return
  }
}

// CHECK-LABEL: func.func @loop_iter_arg_not_split(
// CHECK:         memref.store %arg3, %arg0[%{{.+}}] : memref<16xf64>

// -----

// Negative: conditional in an outer AffineScope must not be cloned into a
// nested AffineScope (gpu.launch).
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @cross_affine_scope_not_split(%out: memref<8xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      gpu.launch blocks(%bx, %by, %bz) in (%sbx = %c1, %sby = %c1, %sbz = %c1)
                 threads(%tx, %ty, %tz) in (%stx = %c1, %sty = %c1, %stz = %c1) {
        affine.for %j = 1 to 5 {
          %r = arith.remui %idx, %j : index
          memref.store %v, %out[%r] : memref<8xf64>
        }
        gpu.terminator
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @cross_affine_scope_not_split(
// CHECK:         gpu.launch
// CHECK-NOT:     affine.if
// CHECK:         memref.store %arg1, %arg0[%{{.+}}] : memref<8xf64>
