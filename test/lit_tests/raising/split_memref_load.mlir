// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// Upwind 3-way neighbor lookup: f[i, j + 1 + ifelse(u > 0, -1, ifelse(u < 0, 1, 0))]
// lowered via arith.select and arith.extui i1 -> i64 over a linearized 2D index.
// Splitting the load exposes three affine indices and lets divui/remui fold.

#map = affine_map<(d0, d1) -> (d0 * 56 + d1 + 1)>
module {
  func.func @upwind_three_way(%out: memref<22x54xf64>, %f: memref<22x56xf64>, %u: memref<22x54xf64>) {
    %c56 = arith.constant 56 : index
    %c-1_i64 = arith.constant -1 : i64
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i, %j) = (0, 0) to (22, 54) {
      %uv = affine.load %u[%i, %j] : memref<22x54xf64>
      %lt = arith.cmpf olt, %uv, %cst : f64
      %ext = arith.extui %lt : i1 to i64
      %le = arith.cmpf uge, %cst, %uv : f64
      %off64 = arith.select %le, %ext, %c-1_i64 : i64
      %off = arith.index_cast %off64 : i64 to index
      %base = affine.apply #map(%i, %j)
      %lin = arith.addi %base, %off : index
      %col = arith.remui %lin, %c56 : index
      %row = arith.divui %lin, %c56 : index
      %v = memref.load %f[%row, %col] : memref<22x56xf64>
      affine.store %v, %out[%i, %j] : memref<22x54xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @upwind_three_way(
// CHECK-NOT:     memref.load
// CHECK:         %[[LT:.+]] = arith.cmpf olt
// CHECK:         %[[LE:.+]] = arith.cmpf uge
// CHECK:         %[[R:.+]] = scf.if %[[LE]] -> (f64) {
// CHECK:           %[[INNER:.+]] = scf.if %[[LT]] -> (f64) {
// CHECK:             %[[V2:.+]] = affine.load %arg1[%[[I:.+]], %[[J:.+]] + 2]
// CHECK:             scf.yield %[[V2]] : f64
// CHECK:           } else {
// CHECK:             %[[V1:.+]] = affine.load %arg1[%[[I]], %[[J]] + 1]
// CHECK:             scf.yield %[[V1]] : f64
// CHECK:           }
// CHECK:           scf.yield %[[INNER]] : f64
// CHECK:         } else {
// CHECK:           %[[V0:.+]] = affine.load %arg1[%[[I]], %[[J]]]
// CHECK:           scf.yield %[[V0]] : f64
// CHECK:         }
// CHECK:         affine.store %[[R]], %arg0[%[[I]], %[[J]]]
// CHECK-NOT:     memref.load

// -----

// Signed and unsigned i1 casts/extensions: extsi/index_cast map true -> -1,
// while extui/index_castui map true -> 1 (and false -> 0 for all).

module {
  func.func @bool_int_casts(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %es = arith.extsi %p : i1 to i64
      %es_idx = arith.index_cast %es : i64 to index
      %ic = arith.index_cast %p : i1 to index
      %icu = arith.index_castui %p : i1 to index
      %base = arith.addi %i, %c1 : index
      %idx0 = arith.addi %base, %es_idx : index
      %idx1 = arith.addi %base, %ic : index
      %idx2 = arith.addi %base, %icu : index
      %v0 = memref.load %f[%idx0] : memref<8xf64>
      %v1 = memref.load %f[%idx1] : memref<8xf64>
      %v2 = memref.load %f[%idx2] : memref<8xf64>
      %s0 = arith.addf %v0, %v1 : f64
      %s1 = arith.addf %s0, %v2 : f64
      affine.store %s1, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @bool_int_casts(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %[[P:.+]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:         }
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I]]] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:         }
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I]] + 2] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:         }
// CHECK-NOT:     memref.load

// -----

// Unsigned cast of a narrow sign-extended i1 (`extsi i1 -> i8`, then
// `index_castui i8 -> index` or `extui i8 -> i64` + `index_cast`): `true`
// produces 0xFF = 255, not -1.

module {
  func.func @extsi_i8_then_unsigned_casts(%out: memref<4xf64>, %f: memref<260xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %es = arith.extsi %p : i1 to i8
      %ui = arith.index_castui %es : i8 to index
      %eu = arith.extui %es : i8 to i64
      %eui = arith.index_cast %eu : i64 to index
      %idx0 = arith.addi %i, %ui : index
      %idx1 = arith.addi %i, %eui : index
      %v0 = memref.load %f[%idx0] : memref<260xf64>
      %v1 = memref.load %f[%idx1] : memref<260xf64>
      %s = arith.addf %v0, %v1 : f64
      affine.store %s, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @extsi_i8_then_unsigned_casts(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %[[P:.+]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]] + 255] : memref<260xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]]] : memref<260xf64>
// CHECK:         }
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I]] + 255] : memref<260xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]]] : memref<260xf64>
// CHECK:         }
// CHECK-NOT:     memref.load

// -----

// `index_castui` of an `i1` `arith.select` whose condition `%q` was split on
// another index resolves `true` to `+1` (not `-1`).

module {
  func.func @index_castui_of_resolved_select_i1(%out: memref<4xf64>, %f: memref<8x8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %false = arith.constant false
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %q = arith.cmpf ogt, %uv, %cst : f64
      %row = arith.select %q, %i, %c0 : index
      %b = arith.select %q, %true, %false : i1
      %e = arith.index_castui %b : i1 to index
      %col = arith.addi %i, %e : index
      %v = memref.load %f[%row, %col] : memref<8x8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @index_castui_of_resolved_select_i1(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg1[0, %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }

// -----

// `index_castui` of wrapping `i1` arithmetic (`addi %b, %true : i1`) must not
// treat `i1` addition as integer addition: when `%b` resolves to `true`,
// `true + true` wraps to `false` (0), not -2.

module {
  func.func @index_castui_of_i1_addi(%out: memref<4xf64>, %f: memref<8x8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %false = arith.constant false
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %q = arith.cmpf ogt, %uv, %cst : f64
      %row = arith.select %q, %i, %c0 : index
      %b = arith.select %q, %true, %false : i1
      %sum_i1 = arith.addi %b, %true : i1
      %e = arith.index_castui %sum_i1 : i1 to index
      %col = arith.addi %i, %e : index
      %v = memref.load %f[%row, %col] : memref<8x8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @index_castui_of_i1_addi(
// CHECK-NOT:     memref.load
// CHECK-NOT:     - 2
// CHECK-NOT:     - 1
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]], %[[I]]] : memref<8x8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[0, %[[I]] + 1] : memref<8x8xf64>
// CHECK:         }

// -----

// A shared i1 predicate used across both index dimensions splits once.

module {
  func.func @shared_predicate_2d(%out: memref<3x4xf64>, %f: memref<4x5xf64>, %u: memref<3x4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    affine.parallel (%i, %j) = (0, 0) to (3, 4) {
      %uv = affine.load %u[%i, %j] : memref<3x4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %ip1 = arith.addi %i, %c1 : index
      %jp1 = arith.addi %j, %c1 : index
      %si = arith.select %p, %i, %ip1 : index
      %sj = arith.select %p, %jp1, %j : index
      %v = memref.load %f[%si, %sj] : memref<4x5xf64>
      affine.store %v, %out[%i, %j] : memref<3x4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @shared_predicate_2d(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[J:.+]] + 1]
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg1[%[[I]] + 1, %[[J]]]
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     scf.if

// -----

// Conditional stride in muli (i * select(p, 1, 2)) resolves to a valid symbol
// on both branches.

module {
  func.func @cond_stride_muli(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %st = arith.select %p, %c1, %c2 : index
      %idx = arith.muli %i, %st : index
      %v = memref.load %f[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @cond_stride_muli(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] * 2] : memref<8xf64>
// CHECK:         }

// -----

// Mix of affine.if and data-dependent i1 cast splits into nested conditionals.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @mixed_affine_if_and_cast(%out: memref<6xf64>, %f: memref<7xf64>, %u: memref<6xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    affine.parallel (%i) = (0) to (6) {
      %uv = affine.load %u[%i] : memref<6xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %cl = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %d = arith.index_castui %p : i1 to index
      %idx = arith.addi %cl, %d : index
      %v = memref.load %f[%idx] : memref<7xf64>
      affine.store %v, %out[%i] : memref<6xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @mixed_affine_if_and_cast(
// CHECK-NOT:     memref.load
// CHECK-COUNT-4: affine.load %arg1[

// -----

// `scf.if` with outside-defined yields (including multi-result `scf.if`)
// inside an outer guard (so `LiftMemrefRead` cannot hoist it) splits in place,
// while an `scf.if` yielding a branch-local value is rejected.

module {
  func.func @scf_if_outside_yields(%out: memref<4xf64>, %f: memref<8x8xf64>, %u: memref<4xf64>, %g: i1) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %ip1 = arith.addi %i, %c1 : index
      %row, %col = scf.if %p -> (index, index) {
        scf.yield %i, %ip1 : index, index
      } else {
        scf.yield %c0, %i : index, index
      }
      scf.if %g {
        %v = memref.load %f[%row, %col] : memref<8x8xf64>
        affine.store %v, %out[%i] : memref<4xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @scf_if_outside_yields(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      %[[R:.+]] = scf.if %{{.+}} -> (f64) {
// CHECK-NEXT:        %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[A]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[B:.+]] = affine.load %arg1[0, %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[B]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<4xf64>
// CHECK-NEXT:    }

// -----

// Negative: `scf.if` yielding a value computed inside its branch cannot be
// substituted at the load (guarded so `LiftMemrefRead` cannot hoist it).

module {
  func.func @scf_if_branch_local_yield(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>, %g: i1) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c7 = arith.constant 7 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %idx = scf.if %p -> index {
        scf.yield %c0 : index
      } else {
        %sub = arith.subi %c7, %i : index
        scf.yield %sub : index
      }
      scf.if %g {
        %v = memref.load %f[%idx] : memref<8xf64>
        affine.store %v, %out[%i] : memref<4xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @scf_if_branch_local_yield(
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      memref.load %arg1[

// -----

// Multi-hop resolution through select -> scf.if -> extui sharing the same
// predicate (guarded so `LiftMemrefRead` cannot hoist it) splits once.

module {
  func.func @multi_hop_same_pred(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>, %g: i1) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %ext = arith.extui %p : i1 to i64
      %ext_idx = arith.index_cast %ext : i64 to index
      %ifv = scf.if %p -> index {
        scf.yield %ext_idx : index
      } else {
        scf.yield %c0 : index
      }
      %sel = arith.select %p, %ifv, %c0 : index
      %idx = arith.addi %i, %sel : index
      scf.if %g {
        %v = memref.load %f[%idx] : memref<8xf64>
        affine.store %v, %out[%i] : memref<4xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @multi_hop_same_pred(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      %[[R:.+]] = scf.if %{{.+}} -> (f64) {
// CHECK-NEXT:        %[[A:.+]] = affine.load %arg1[%[[I:.+]] + 1] : memref<8xf64>
// CHECK-NEXT:        scf.yield %[[A]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[B:.+]] = affine.load %arg1[%[[I]]] : memref<8xf64>
// CHECK-NEXT:        scf.yield %[[B]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<4xf64>
// CHECK-NEXT:    }

// -----

// Lowered floordiv with a conditional in its lhs splits on the conditional
// (not on the lowered division's own sign select) and folds both leaves.

module {
  func.func @lowered_div_conditional_lhs(%out: memref<8xf64>, %f: memref<8xf64>, %u: memref<8xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c-1 = arith.constant -1 : index
    %c4 = arith.constant 4 : index
    affine.parallel (%i) = (0) to (8) {
      %uv = affine.load %u[%i] : memref<8xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %x = arith.select %p, %i, %c0 : index
      %neg = arith.cmpi slt, %x, %c0 : index
      %m1x = arith.subi %c-1, %x : index
      %num = arith.select %neg, %m1x, %x : index
      %q = arith.divsi %num, %c4 : index
      %corr = arith.subi %c-1, %q : index
      %fdiv = arith.select %neg, %corr, %q : index
      %v = memref.load %f[%fdiv] : memref<8xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @lowered_div_conditional_lhs(
// CHECK-NOT:     memref.load
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]] floordiv 4] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[0] : memref<8xf64>
// CHECK:         }
// CHECK-NOT:     scf.if

// -----

// Alignment and discardable attributes on `memref.load` are preserved on all
// split `affine.load` leaves.

module {
  func.func @preserves_load_attrs(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %ip1 = arith.addi %i, %c1 : index
      %idx = arith.select %p, %i, %ip1 : index
      %v = memref.load %f[%idx] alignment(8) {ordering = 0 : i64} : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @preserves_load_attrs(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] {alignment = 8 : i64, ordering = 0 : i64} : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] {alignment = 8 : i64, ordering = 0 : i64} : memref<8xf64>
// CHECK:         }

// -----

// The split takes the place of the load, staying after an intervening store to
// the same memref.

module {
  func.func @stays_in_place_after_store(%m: memref<6xf64>, %u: memref<6xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 1 to 5 {
      %uv = affine.load %u[%i] : memref<6xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %im1 = arith.subi %i, %c1 : index
      %ip1 = arith.addi %i, %c1 : index
      %idx = arith.select %p, %im1, %ip1 : index
      affine.store %c7, %m[%i] : memref<6xf64>
      %v = memref.load %m[%idx] : memref<6xf64>
      affine.store %v, %m[%i] : memref<6xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @stays_in_place_after_store(
// CHECK-NOT:     memref.load
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]]] : memref<6xf64>
// CHECK-NEXT:    scf.if %{{.+}} -> (f64) {

// -----

// Exact leaf-budget boundary: 3 independent predicates -> 8 leaves (split).

module {
  func.func @eight_leaves_exact(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %c0 = arith.constant 0.0 : f64
    %c1 = arith.constant 1.0 : f64
    %cm1 = arith.constant -1.0 : f64
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p0 = arith.cmpf ogt, %uv, %cm1 : f64
      %p1 = arith.cmpf ogt, %uv, %c0 : f64
      %p2 = arith.cmpf ogt, %uv, %c1 : f64
      %a0 = arith.index_castui %p0 : i1 to index
      %a1 = arith.index_castui %p1 : i1 to index
      %a2 = arith.index_castui %p2 : i1 to index
      %s0 = arith.addi %i, %a0 : index
      %s1 = arith.addi %s0, %a1 : index
      %idx = arith.addi %s1, %a2 : index
      %v = memref.load %f[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @eight_leaves_exact(
// CHECK-NOT:     memref.load
// CHECK-COUNT-8: affine.load %arg1[

// -----

// Exact leaf-budget boundary: 9-leaf chain exceeds cap (8) and stays memref.load.

module {
  func.func @nine_leaves_rejected(%out: memref<4xf64>, %f: memref<16xf64>, %u: memref<4xf64>) {
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    %f2 = arith.constant 2.0 : f64
    %f3 = arith.constant 3.0 : f64
    %f4 = arith.constant 4.0 : f64
    %f5 = arith.constant 5.0 : f64
    %f6 = arith.constant 6.0 : f64
    %f7 = arith.constant 7.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c5 = arith.constant 5 : index
    %c6 = arith.constant 6 : index
    %c7 = arith.constant 7 : index
    %c8 = arith.constant 8 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p0 = arith.cmpf ogt, %uv, %f0 : f64
      %p1 = arith.cmpf ogt, %uv, %f1 : f64
      %p2 = arith.cmpf ogt, %uv, %f2 : f64
      %p3 = arith.cmpf ogt, %uv, %f3 : f64
      %p4 = arith.cmpf ogt, %uv, %f4 : f64
      %p5 = arith.cmpf ogt, %uv, %f5 : f64
      %p6 = arith.cmpf ogt, %uv, %f6 : f64
      %p7 = arith.cmpf ogt, %uv, %f7 : f64
      %s7 = arith.select %p7, %c7, %c8 : index
      %s6 = arith.select %p6, %c6, %s7 : index
      %s5 = arith.select %p5, %c5, %s6 : index
      %s4 = arith.select %p4, %c4, %s5 : index
      %s3 = arith.select %p3, %c3, %s4 : index
      %s2 = arith.select %p2, %c2, %s3 : index
      %s1 = arith.select %p1, %c1, %s2 : index
      %s0 = arith.select %p0, %c0, %s1 : index
      %idx = arith.addi %i, %s0 : index
      %v = memref.load %f[%idx] : memref<16xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @nine_leaves_rejected(
// CHECK:         memref.load %arg1[

// -----

// Negative: a branch arm reads a runtime index table, so splitting cannot make
// all leaves affine.

module {
  func.func @runtime_table_arm(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>, %rt: memref<4xindex>) {
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %ti = affine.load %rt[%i] : memref<4xindex>
      %idx = arith.select %p, %i, %ti : index
      %v = memref.load %f[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @runtime_table_arm(
// CHECK:         memref.load %arg1[

// -----

// Dividing by a select of strictly positive constants splits into valid affine
// floor divisions on both branches.

module {
  func.func @div_by_positive_select(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %d = arith.select %p, %c1, %c2 : index
      %q = arith.divui %i, %d : index
      %v = memref.load %f[%q] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @div_by_positive_select(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %{{.+}} -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] floordiv 2] : memref<8xf64>
// CHECK:         }

// -----

// Negative: dividing by a conditional that can be zero on a branch is rejected
// (direct select, symbolic `index_castui %p`, and indirect `addi %c0, index_castui %p`,
// as well as symbolic dividend `divui %n, index_castui %p`).

module {
  func.func @div_by_zero_select_rejected(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %d = arith.select %p, %c2, %c0 : index
      %q = arith.divui %i, %d : index
      %v = memref.load %f[%q] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @div_by_zero_select_rejected(
// CHECK:         memref.load %arg1[

// -----

module {
  func.func @div_by_symbolic_cond_zero_rejected(%out: memref<4xf64>, %f: memref<8x8xf64>, %p: i1, %n: index) {
    %c0 = arith.constant 0 : index
    affine.parallel (%i) = (0) to (4) {
      %d = arith.index_castui %p : i1 to index
      %q0 = arith.divui %i, %d : index
      %d_ind = arith.addi %c0, %d : index
      %q1 = arith.divui %i, %d_ind : index
      %q2 = arith.divui %n, %d : index
      %row = arith.select %p, %i, %c0 : index
      %v0 = memref.load %f[%row, %q0] : memref<8x8xf64>
      %v1 = memref.load %f[%row, %q1] : memref<8x8xf64>
      %v2 = memref.load %f[%row, %q2] : memref<8x8xf64>
      %s0 = arith.addf %v0, %v1 : f64
      %s1 = arith.addf %s0, %v2 : f64
      affine.store %s1, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @div_by_symbolic_cond_zero_rejected(
// CHECK-NOT:     scf.if
// CHECK-COUNT-3: memref.load %arg1[

// -----

// Negative: an affine.apply of a sum in another index would fail MoveLoadToAffine
// verification if split.

#map = affine_map<(d0) -> (d0 * 2)>
module {
  func.func @affine_apply_of_sum(%out: memref<4xf64>, %f: memref<8x?xf64>, %u: memref<4xf64>, %n: index) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %row = arith.select %p, %i, %c0 : index
      %sum = arith.addi %i, %n : index
      %col = affine.apply #map(%sum)
      %v = memref.load %f[%row, %col] : memref<8x?xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_apply_of_sum(
// CHECK:         memref.load %arg1[

// -----

// An affine.apply with dim operands used as a multiplier symbol must wait for
// CanonicalizeAffineApply to turn symbol-only dims into symbols (never crash
// verification with `d0 * d1`), and stay unsplit when the dim is a loop IV.

#map = affine_map<(d0) -> (d0 * 2)>
module {
  func.func @muli_affine_apply_dim_sym(%out: memref<4xf64>, %f: memref<64xf64>, %u: memref<4xf64>, %n: index, %m: index) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %sum = arith.addi %n, %m : index
      %s0 = affine.apply #map(%sum)
      %st0 = arith.select %p, %s0, %c1 : index
      %idx0 = arith.muli %i, %st0 : index
      %v0 = memref.load %f[%idx0] : memref<64xf64>
      %s1 = affine.apply #map(%n)
      %a1 = arith.addi %s1, %c1 : index
      %st1 = arith.select %p, %a1, %c1 : index
      %idx1 = arith.muli %i, %st1 : index
      %v1 = memref.load %f[%idx1] : memref<64xf64>
      %s = arith.addf %v0, %v1 : f64
      affine.store %s, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @muli_affine_apply_dim_sym(
// CHECK-NOT:     memref.load
// CHECK:         affine.load %arg1[%[[I:.+]] * (symbol(%{{.+}}) * 2)] : memref<64xf64>
// CHECK:         affine.load %arg1[%[[I]] * (symbol(%arg3) * 2 + 1)] : memref<64xf64>

// -----

#map = affine_map<(d0) -> (d0 * 2)>
module {
  func.func @muli_affine_apply_iv_rejected(%out: memref<4xf64>, %f: memref<64xf64>, %u: memref<4xf64>, %n: index) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %sum = arith.addi %i, %n : index
      %s = affine.apply #map(%sum)
      %st = arith.select %p, %s, %c1 : index
      %idx = arith.muli %i, %st : index
      %v = memref.load %f[%idx] : memref<64xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @muli_affine_apply_iv_rejected(
// CHECK:         memref.load %arg1[

// -----

// Negative: an affine.apply with a non-affine map in another index is rejected.

#map = affine_map<(d0)[s0] -> (d0 * s0)>
module {
  func.func @affine_apply_not_affine(%out: memref<4xf64>, %f: memref<8x64xf64>, %u: memref<4xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %row = arith.select %p, %i, %c0 : index
      %next = arith.addi %i, %c1 : index
      %col = affine.apply #map(%i)[%next]
      %v = memref.load %f[%row, %col] : memref<8x64xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_apply_not_affine(
// CHECK:         memref.load %arg1[

// -----

// Negative: a partly-affine conditional over a symbol (one index result counts
// as a symbol already) must not be substituted with its yields (%i * %i).

#set = affine_set<()[s0] : (s0 - 5 >= 0)>
module {
  func.func @partly_affine_conditional(%out: memref<8xf64>, %f: memref<64xf64>, %n: index) {
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    affine.for %i = 0 to 8 {
      %i64 = arith.index_cast %i : index to i64
      %scale, %wide = affine.if #set()[%n] -> (index, i64) {
        affine.yield %i, %i64 : index, i64
      } else {
        affine.yield %c0, %c0_i64 : index, i64
      }
      %narrow = arith.index_cast %wide : i64 to index
      %idx = arith.muli %narrow, %scale : index
      %v = memref.load %f[%idx] : memref<64xf64>
      affine.store %v, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @partly_affine_conditional(
// CHECK:         memref.load %arg1[
