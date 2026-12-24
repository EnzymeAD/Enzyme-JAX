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

// scf.if index with an intervening aliasing store to %out: the split stays IN
// PLACE after the intervening store (never reordered above it).
module {
  func.func @scf_if_preserves_memory_order(%out: memref<8xf64>, %val: f64, %cond: i1) {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.000000e+00 : f64
    affine.for %i = 0 to 8 {
      %idx = scf.if %cond -> index {
        scf.yield %i : index
      } else {
        scf.yield %c0 : index
      }
      affine.store %cst, %out[%i] : memref<8xf64>
      memref.store %val, %out[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @scf_if_preserves_memory_order(
// CHECK:         affine.store %cst, %arg0[%[[I:.+]]] : memref<8xf64>
// CHECK-NEXT:    scf.if %arg2 {
// CHECK-NEXT:      affine.store %arg1, %arg0[%[[I]]] : memref<8xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %arg1, %arg0[0] : memref<8xf64>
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
// nested AffineScope (gpu.launch). `arith.shli %j, %idx` is pure and would
// become a valid affine index under both constant-shift branches if not for
// the AffineScope guard.
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @cross_affine_scope_not_split(%out: memref<32xf64>, %v: f64) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        affine.yield %c1 : index
      } else {
        affine.yield %c2 : index
      }
      gpu.launch blocks(%bx, %by, %bz) in (%sbx = %c1, %sby = %c1, %sbz = %c1)
                 threads(%tx, %ty, %tz) in (%stx = %c1, %sty = %c1, %stz = %c1) {
        affine.for %j = 0 to 4 {
          %r = arith.shli %j, %idx : index
          memref.store %v, %out[%r] : memref<32xf64>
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
// CHECK:         memref.store %arg1, %arg0[%{{.+}}] : memref<32xf64>

// -----

// Negative: affine.apply with a conditional-dependent symbol operand must not
// be cloned with a dimensional replacement (would violate AffineApplyOp
// verification and produce a non-affine map). Using `%idx` as a second index
// bypasses MoveStoreToAffine while both indices would satisfy isValidIndex
// under substitution, so only the symbol-operand guard blocks the split.
#map = affine_map<(d0)[s0] -> (d0 * s0)>
module {
  func.func @affine_apply_symbol_operand_not_split(%out: memref<64x8xf64>, %v: f64, %cond: i1) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %idx = scf.if %cond -> index {
        scf.yield %i : index
      } else {
        scf.yield %c0 : index
      }
      %s = affine.apply #map(%i)[%idx]
      memref.store %v, %out[%s, %idx] : memref<64x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_apply_symbol_operand_not_split(
// CHECK:         %[[S:.+]] = affine.apply #map(%{{.+}})[%[[IDX:.+]]]
// CHECK:         memref.store %arg1, %arg0[%[[S]], %[[IDX]]] : memref<64x8xf64>

// -----

// Negative: chained conditionals where both branches of the outer conditional
// depend on the inner conditional must not split (prevents 2^N blowup).
module {
  func.func @chained_conditionals_not_split(%out: memref<64xf64>, %v: f64, %c1_b: i1, %c2_b: i1) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.for %i = 0 to 8 {
      %o1 = scf.if %c1_b -> index {
        %t = arith.addi %i, %c1 : index
        scf.yield %t : index
      } else {
        scf.yield %i : index
      }
      %o2 = scf.if %c2_b -> index {
        %t = arith.addi %o1, %c2 : index
        scf.yield %t : index
      } else {
        scf.yield %o1 : index
      }
      memref.store %v, %out[%o2] : memref<64xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @chained_conditionals_not_split(
// CHECK:         %[[O2:.+]] = scf.if %arg3 -> (index) {
// CHECK:         memref.store %arg1, %arg0[%[[O2]]] : memref<64xf64>

// -----

// Negative: non-affine yields (loaded before the conditional) cannot promote
// to affine.store in either branch, so splitting would only duplicate scatters.
module {
  func.func @non_affine_yields_not_split(%out: memref<8xf64>, %idxs: memref<8xindex>, %cond: i1, %v: f64) {
    affine.for %i = 0 to 8 {
      %a = affine.load %idxs[%i] : memref<8xindex>
      %b = affine.load %idxs[-%i + 7] : memref<8xindex>
      %idx = scf.if %cond -> index {
        scf.yield %a : index
      } else {
        scf.yield %b : index
      }
      memref.store %v, %out[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @non_affine_yields_not_split(
// CHECK:         %[[IDX:.+]] = scf.if %arg2 -> (index) {
// CHECK:         memref.store %arg3, %arg0[%[[IDX]]] : memref<8xf64>

// -----

// Negative: non-affine sibling index prevents promotion to affine.store in
// both branches, so splitting on the conditional index is unprofitable.
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @non_affine_sibling_index_not_split(%out: memref<8x8xf64>, %cols: memref<8xindex>, %v: f64) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %row = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %col = affine.load %cols[%i] : memref<8xindex>
      memref.store %v, %out[%row, %col] : memref<8x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @non_affine_sibling_index_not_split(
// CHECK:         %[[ROW:.+]] = affine.if #set(%{{.+}}) -> index {
// CHECK:         memref.store %arg2, %arg0[%[[ROW]], %{{.+}}] : memref<8x8xf64>
