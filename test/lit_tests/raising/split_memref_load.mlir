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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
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
// folds to 0xFF = 255, not -1.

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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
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

// `extsi` of `i1` to a type wider than 64 bits (`i128`): both SplitMemrefLoad
// and MoveExtToAffine sign-extend `true` to all-ones (-1 : i128), not 2^64 - 1.

module {
  func.func @extsi_i1_to_i128(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>, %o128: memref<4xi128>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %es = arith.extsi %p : i1 to i128
      %ic = arith.index_cast %es : i128 to index
      %base = arith.addi %i, %c1 : index
      %idx = arith.addi %base, %ic : index
      %v = memref.load %f[%idx] : memref<8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
      %c = arith.cmpi slt, %i, %c2 : index
      %e = arith.extsi %c : i1 to i128
      affine.store %e, %o128[%i] : memref<4xi128>
    }
    return
  }
}

// CHECK-LABEL: func.func @extsi_i1_to_i128(
// CHECK-DAG:     %[[CM1:.+]] = arith.constant -1 : i128
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : i128
// CHECK-NOT:     18446744073709551615
// CHECK-NOT:     memref.load
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:         }
// CHECK:         affine.if
// CHECK-NEXT:      affine.yield %[[CM1]] : i128
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.yield %[[C0]] : i128
// CHECK-NEXT:    }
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
// CHECK:         %[[Q:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[Q]] -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg1[0, %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// `index_castui` of wrapping `i1` arithmetic (`addi %b, %true : i1`) folds in
// `i1` arithmetic: when `%b` is `true`, `true + true` is `false` (0); when
// `%b` is `false`, `false + true` is `true` (1).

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
// CHECK:         %[[Q:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[Q]] -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg1[0, %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// `index_castui` of `i1` arithmetic with a non-constant `i1` operand splits
// directly on the `i1` sum rather than lowering `i1` addition as integer math.

module {
  func.func @index_castui_of_nonconst_i1_addi(%out: memref<4xf64>, %f: memref<8x8xf64>, %u: memref<4xf64>, %n1: i1) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %true = arith.constant true
    %false = arith.constant false
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %q = arith.cmpf ogt, %uv, %cst : f64
      %row = arith.select %q, %i, %c0 : index
      %b = arith.select %q, %true, %false : i1
      %sum_i1 = arith.addi %b, %n1 : i1
      %e = arith.index_castui %sum_i1 : i1 to index
      %col = arith.addi %i, %e : index
      %v = memref.load %f[%row, %col] : memref<8x8xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @index_castui_of_nonconst_i1_addi(
// CHECK-NOT:     memref.load
// CHECK:         %[[Q:.+]] = arith.cmpf ogt
// CHECK:         %[[SUM:.+]] = arith.addi %{{.+}}, %arg3 : i1
// CHECK:         scf.if %[[Q]] -> (f64) {
// CHECK-NEXT:      %[[T:.+]] = scf.if %[[SUM]] -> (f64) {
// CHECK-NEXT:        %[[TT:.+]] = affine.load %arg1[%[[I:.+]], %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[TT]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[TF:.+]] = affine.load %arg1[%[[I]], %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[TF]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      scf.yield %[[T]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[E:.+]] = scf.if %[[SUM]] -> (f64) {
// CHECK-NEXT:        %[[ET:.+]] = affine.load %arg1[0, %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[ET]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[EF:.+]] = affine.load %arg1[0, %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[EF]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      scf.yield %[[E]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[J:.+]] + 1]
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg1[%[[I]] + 1, %[[J]]]
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     scf.if

// -----

// Two index dimensions depending on different predicates split into four
// leaves with exact indices.

module {
  func.func @two_indices_different_preds(%out: memref<3x4xf64>, %f: memref<4x5xf64>, %u: memref<3x4xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %f0 = arith.constant 0.0 : f64
    %f1 = arith.constant 1.0 : f64
    affine.parallel (%i, %j) = (0, 0) to (3, 4) {
      %uv = affine.load %u[%i, %j] : memref<3x4xf64>
      %p = arith.cmpf ogt, %uv, %f0 : f64
      %q = arith.cmpf ogt, %uv, %f1 : f64
      %row = arith.select %p, %i, %c0 : index
      %col = arith.select %q, %j, %c1 : index
      %v = memref.load %f[%row, %col] : memref<4x5xf64>
      affine.store %v, %out[%i, %j] : memref<3x4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @two_indices_different_preds(
// CHECK-NOT:     memref.load
// CHECK:         %[[P:.+]] = arith.cmpf ogt, %{{.+}}, %cst
// CHECK:         %[[Q:.+]] = arith.cmpf ogt, %{{.+}}, %cst
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[T:.+]] = scf.if %[[Q]] -> (f64) {
// CHECK-NEXT:        %[[TT:.+]] = affine.load %arg1[%[[I:.+]], %[[J:.+]]] : memref<4x5xf64>
// CHECK-NEXT:        scf.yield %[[TT]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[TF:.+]] = affine.load %arg1[%[[I]], 1] : memref<4x5xf64>
// CHECK-NEXT:        scf.yield %[[TF]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      scf.yield %[[T]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[E:.+]] = scf.if %[[Q]] -> (f64) {
// CHECK-NEXT:        %[[ET:.+]] = affine.load %arg1[0, %[[J]]] : memref<4x5xf64>
// CHECK-NEXT:        scf.yield %[[ET]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[EF:.+]] = affine.load %arg1[0, 1] : memref<4x5xf64>
// CHECK-NEXT:        scf.yield %[[EF]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      scf.yield %[[E]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// Direct `affine.if` index inside a guard (so LiftMemrefRead cannot lift it):
// verifies exact then and else subscripts on the split load.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @affine_if_then_else_load(%out: memref<6xf64>, %f: memref<7xf64>, %g: i1) {
    %c0 = arith.constant 0 : index
    affine.parallel (%i) = (0) to (6) {
      %cl = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      scf.if %g {
        %v = memref.load %f[%cl] : memref<7xf64>
        affine.store %v, %out[%i] : memref<6xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_if_then_else_load(
// CHECK-NOT:     memref.load
// CHECK:         scf.if %arg2 {
// CHECK-NEXT:      %[[R:.+]] = affine.if #set(%[[I:.+]]) -> f64 {
// CHECK-NEXT:        %[[T:.+]] = affine.load %arg1[%[[I]]] : memref<7xf64>
// CHECK-NEXT:        affine.yield %[[T]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[E:.+]] = affine.load %arg1[0] : memref<7xf64>
// CHECK-NEXT:        affine.yield %[[E]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<6xf64>
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// Mix of `affine.if` and data-dependent `i1` cast inside a guard (so
// LiftMemrefRead cannot preempt the `affine.if` split): verifies exact nested
// structure and all four leaf subscripts.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @mixed_affine_if_and_cast(%out: memref<6xf64>, %f: memref<7xf64>, %u: memref<6xf64>, %g: i1) {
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
      scf.if %g {
        %v = memref.load %f[%idx] : memref<7xf64>
        affine.store %v, %out[%i] : memref<6xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @mixed_affine_if_and_cast(
// CHECK-NOT:     memref.load
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      %[[R:.+]] = affine.if #set(%[[I:.+]]) -> f64 {
// CHECK-NEXT:        %[[T:.+]] = scf.if %[[P]] -> (f64) {
// CHECK-NEXT:          %[[TT:.+]] = affine.load %arg1[%[[I]] + 1] : memref<7xf64>
// CHECK-NEXT:          scf.yield %[[TT]] : f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          %[[TF:.+]] = affine.load %arg1[%[[I]]] : memref<7xf64>
// CHECK-NEXT:          scf.yield %[[TF]] : f64
// CHECK-NEXT:        }
// CHECK-NEXT:        affine.yield %[[T]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[E:.+]] = scf.if %[[P]] -> (f64) {
// CHECK-NEXT:          %[[ET:.+]] = affine.load %arg1[1] : memref<7xf64>
// CHECK-NEXT:          scf.yield %[[ET]] : f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          %[[EF:.+]] = affine.load %arg1[0] : memref<7xf64>
// CHECK-NEXT:          scf.yield %[[EF]] : f64
// CHECK-NEXT:        }
// CHECK-NEXT:        affine.yield %[[E]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<6xf64>
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// `scf.if` with outside-defined yields (including multi-result `scf.if`)
// inside an outer guard splits in place.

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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      %[[R:.+]] = scf.if %[[P]] -> (f64) {
// CHECK-NEXT:        %[[A:.+]] = affine.load %arg1[%[[I:.+]], %[[I]] + 1] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[A]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[B:.+]] = affine.load %arg1[0, %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:        scf.yield %[[B]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<4xf64>
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// Multi-hop resolution through select -> scf.if -> extui sharing the same
// predicate splits once.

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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      %[[R:.+]] = scf.if %[[P]] -> (f64) {
// CHECK-NEXT:        %[[A:.+]] = affine.load %arg1[%[[I:.+]] + 1] : memref<8xf64>
// CHECK-NEXT:        scf.yield %[[A]] : f64
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %[[B:.+]] = affine.load %arg1[%[[I]]] : memref<8xf64>
// CHECK-NEXT:        scf.yield %[[B]] : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      affine.store %[[R]], %arg0[%[[I]]] : memref<4xf64>
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// Lowered floordiv, ceildiv, and mod with a conditional in their lhs split on
// the conditional (not on the division's own sign select) and fold each leaf.

module {
  func.func @lowered_div_conditional_lhs(%out: memref<8xf64>, %f: memref<8xf64>, %u: memref<8xf64>) {
    %cst = arith.constant 0.0 : f64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c-1 = arith.constant -1 : index
    %c3 = arith.constant 3 : index
    affine.parallel (%i) = (0) to (8) {
      %uv = affine.load %u[%i] : memref<8xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %x = arith.select %p, %i, %c0 : index

      // floordiv 3
      %neg = arith.cmpi slt, %x, %c0 : index
      %m1x = arith.subi %c-1, %x : index
      %fnum = arith.select %neg, %m1x, %x : index
      %fq = arith.divsi %fnum, %c3 : index
      %fcorr = arith.subi %c-1, %fq : index
      %fdiv = arith.select %neg, %fcorr, %fq : index
      %v0 = memref.load %f[%fdiv] : memref<8xf64>

      // ceildiv 3
      %le0 = arith.cmpi sle, %x, %c0 : index
      %xm1 = arith.subi %x, %c1 : index
      %cnum = arith.select %le0, %x, %xm1 : index
      %cq = arith.divsi %cnum, %c3 : index
      %cqp1 = arith.addi %cq, %c1 : index
      %cdiv = arith.select %le0, %cq, %cqp1 : index
      %v1 = memref.load %f[%cdiv] : memref<8xf64>

      // mod 3
      %rem = arith.remsi %x, %c3 : index
      %rneg = arith.cmpi slt, %rem, %c0 : index
      %rcorr = arith.addi %rem, %c3 : index
      %mod = arith.select %rneg, %rcorr, %rem : index
      %v2 = memref.load %f[%mod] : memref<8xf64>

      %s0 = arith.addf %v0, %v1 : f64
      %s1 = arith.addf %s0, %v2 : f64
      affine.store %s1, %out[%i] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @lowered_div_conditional_lhs(
// CHECK-NOT:     memref.load
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[F0:.+]] = affine.load %arg1[%[[I:.+]] floordiv 3] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[F0]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[F1:.+]] = affine.load %arg1[0] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[F1]] : f64
// CHECK-NEXT:    }
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[C0:.+]] = affine.load %arg1[(%[[I]] - 1) floordiv 3 + 1] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[C0]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C1:.+]] = affine.load %arg1[0] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[C1]] : f64
// CHECK-NEXT:    }
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[M0:.+]] = affine.load %arg1[%[[I]] mod 3] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[M0]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[M1:.+]] = affine.load %arg1[0] : memref<8xf64>
// CHECK-NEXT:      scf.yield %[[M1]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     scf.if
// CHECK-NOT:     memref.load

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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         scf.if %[[P]] -> (f64) {
// CHECK:           affine.load %arg1[%[[I:.+]]] {alignment = 8 : i64, ordering = 0 : i64} : memref<8xf64>
// CHECK:         } else {
// CHECK:           affine.load %arg1[%[[I]] + 1] {alignment = 8 : i64, ordering = 0 : i64} : memref<8xf64>
// CHECK:         }
// CHECK-NOT:     memref.load

// -----

// The split takes the place of the load, staying after an intervening store to
// the same memref, including when an inactive leaf is out of bounds at an
// endpoint of `affine.parallel`.

module {
  func.func @stays_in_place_after_store(%m: memref<6xf64>, %u: memref<6xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7.0 : f64
    affine.parallel (%i) = (0) to (6) {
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
// CHECK:         %[[P:.+]] = arith.cmpf ogt
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]]] : memref<6xf64>
// CHECK-NEXT:    scf.if %[[P]] -> (f64) {
// CHECK-NEXT:      %[[A:.+]] = affine.load %arg0[%[[I]] - 1] : memref<6xf64>
// CHECK-NEXT:      scf.yield %[[A]] : f64
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[B:.+]] = affine.load %arg0[%[[I]] + 1] : memref<6xf64>
// CHECK-NEXT:      scf.yield %[[B]] : f64
// CHECK-NEXT:    }
// CHECK-NOT:     memref.load

// -----

// Exact leaf-budget boundary: 3 independent predicates -> 8 leaves (split),
// checking exact nested predicates and all 8 leaf subscripts.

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
// CHECK:         %[[P0:.+]] = arith.cmpf ogt, %{{.+}}, %cst
// CHECK:         %[[P1:.+]] = arith.cmpf ogt, %{{.+}}, %cst
// CHECK:         %[[P2:.+]] = arith.cmpf ogt, %{{.+}}, %cst
// CHECK:         scf.if %[[P0]] -> (f64) {
// CHECK:           scf.if %[[P1]] -> (f64) {
// CHECK:             scf.if %[[P2]] -> (f64) {
// CHECK:               affine.load %arg1[%[[I:.+]] + 3] : memref<8xf64>
// CHECK:             } else {
// CHECK:               affine.load %arg1[%[[I]] + 2] : memref<8xf64>
// CHECK:             }
// CHECK:           } else {
// CHECK:             scf.if %[[P2]] -> (f64) {
// CHECK:               affine.load %arg1[%[[I]] + 2] : memref<8xf64>
// CHECK:             } else {
// CHECK:               affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:             }
// CHECK:           }
// CHECK:         } else {
// CHECK:           scf.if %[[P1]] -> (f64) {
// CHECK:             scf.if %[[P2]] -> (f64) {
// CHECK:               affine.load %arg1[%[[I]] + 2] : memref<8xf64>
// CHECK:             } else {
// CHECK:               affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:             }
// CHECK:           } else {
// CHECK:             scf.if %[[P2]] -> (f64) {
// CHECK:               affine.load %arg1[%[[I]] + 1] : memref<8xf64>
// CHECK:             } else {
// CHECK:               affine.load %arg1[%[[I]]] : memref<8xf64>
// CHECK:             }
// CHECK:           }
// CHECK:         }
// CHECK-NOT:     memref.load

// -----

// `addInBoundsFacts` must not assume an `affine.load` inside an `scf.if`
// executes at every corner of the enclosing `affine.for` loop; otherwise an
// out-of-range inactive leaf produces a contradiction and falsely parallelizes
// the loop.

module {
  func.func @inbounds_under_scf_if_not_parallelized(%m: memref<6xf64>, %u: memref<6xf64>) {
    %cst = arith.constant 0.0 : f64
    %c7 = arith.constant 7.0 : f64
    affine.for %i = 0 to 6 {
      %uv = affine.load %u[%i] : memref<6xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      affine.store %c7, %m[%i] : memref<6xf64>
      %v = scf.if %p -> (f64) {
        %a = affine.load %m[%i - 1] : memref<6xf64>
        scf.yield %a : f64
      } else {
        %b = affine.load %m[%i + 1] : memref<6xf64>
        scf.yield %b : f64
      }
      affine.store %v, %m[%i] : memref<6xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @inbounds_under_scf_if_not_parallelized(
// CHECK-NOT:     affine.parallel
// CHECK:         affine.for %{{.+}} = 0 to 6 {
// CHECK:           scf.if %{{.+}} -> (f64) {
// CHECK:             affine.load %arg0[%{{.+}} - 1] : memref<6xf64>
// CHECK:           } else {
// CHECK:             affine.load %arg0[%{{.+}} + 1] : memref<6xf64>
// CHECK:           }
// CHECK:         }
// CHECK-NOT:     affine.parallel

// -----

// Negative: loads inside a sequential `affine.for` (including an
// `affine.parallel` nested inside an `affine.for`) or straight-line code are
// not split.

module {
  func.func @affine_for_not_split(%f: memref<4x7xf64>, %u: memref<3x6xf64>) {
    %cst = arith.constant 0.0 : f64
    %c1 = arith.constant 1 : index
    %cm1 = arith.constant -1 : i64
    affine.for %i = 0 to 3 {
      affine.parallel (%j) = (0) to (6) {
        %uv = affine.load %u[%i, %j] : memref<3x6xf64>
        %lt = arith.cmpf olt, %uv, %cst : f64
        %ext = arith.extui %lt : i1 to i64
        %le = arith.cmpf uge, %cst, %uv : f64
        %off64 = arith.select %le, %ext, %cm1 : i64
        %off = arith.index_cast %off64 : i64 to index
        %jp1 = arith.addi %j, %c1 : index
        %col = arith.addi %jp1, %off : index
        %v = memref.load %f[%i, %col] : memref<4x7xf64>
        affine.store %v, %f[%i + 1, %j + 1] : memref<4x7xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_for_not_split(
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg0
// CHECK:         memref.load %arg0[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg0
// CHECK:         return

// -----

// Negative: loads inside `scf.while` are not split.

module {
  func.func @scf_while_not_split(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>, %cond: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i) = (0) to (4) {
      scf.while (%k = %c0) : (index) -> index {
        scf.condition(%cond) %k : index
      } do {
      ^bb0(%k: index):
        %uv = affine.load %u[%i] : memref<4xf64>
        %p = arith.cmpf ogt, %uv, %cst : f64
        %ip1 = arith.addi %i, %c1 : index
        %idx = arith.select %p, %i, %ip1 : index
        %v = memref.load %f[%idx] : memref<8xf64>
        affine.store %v, %out[%i] : memref<4xf64>
        %next = arith.addi %k, %c1 : index
        scf.yield %next : index
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @scf_while_not_split(
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: exact leaf-budget boundary: 9-leaf chain exceeds cap (8) and stays
// `memref.load`.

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
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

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
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: `scf.if` yielding a value computed inside its branch cannot be
// substituted at the load.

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
// CHECK-NOT:     affine.load %arg1
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      memref.load %arg1[
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: symbol-position conditionals (including a division wrapped in
// `maxsi` whose divisor comes from a `select`) are not split, so a trapping
// division cannot be specialized or hoisted out of a branch.

module {
  func.func @divui_under_maxsi_not_hoisted(%out: memref<4xf64>, %f: memref<16xf64>,
                                           %u: memref<4xf64>, %n: index, %a: index,
                                           %b: index, %m: index) {
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i) = (0) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %d = arith.select %p, %a, %b : index
      %q = arith.divui %n, %d : index
      %t = arith.maxsi %q, %m : index
      %idx = arith.addi %i, %t : index
      %v = memref.load %f[%idx] : memref<16xf64>
      affine.store %v, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @divui_under_maxsi_not_hoisted(
// CHECK-NOT:     arith.divui %arg3, %arg4
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         affine.parallel
// CHECK:           arith.divui %arg3, %{{.+}}
// CHECK:           memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: symbol-position conditionals in `muli` are not split.

module {
  func.func @cond_stride_muli_rejected(%out: memref<4xf64>, %f: memref<8xf64>, %u: memref<4xf64>) {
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

// CHECK-LABEL: func.func @cond_stride_muli_rejected(
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: dividing by a conditional divisor is rejected.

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
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: unsigned cast of a branch-modified non-constant narrow integer
// (`addi %n8, extsi(%p)`) must not be split, since affine index lowering would
// sign-extend `%n8 - 1` instead of zero-extending `(%n8 - 1) mod 256`.

module {
  func.func @narrow_nonconst_unsigned_cast_rejected(%out: memref<4xf64>, %f: memref<260xf64>,
                                                    %u: memref<4xf64>, %n8: i8) {
    %cst = arith.constant 0.0 : f64
    affine.parallel (%i) = (1) to (4) {
      %uv = affine.load %u[%i] : memref<4xf64>
      %p = arith.cmpf ogt, %uv, %cst : f64
      %es = arith.extsi %p : i1 to i8
      %s = arith.addi %n8, %es : i8
      %ui = arith.index_castui %s : i8 to index
      %eu = arith.extui %s : i8 to i64
      %eui = arith.index_cast %eu : i64 to index
      %idx0 = arith.addi %i, %ui : index
      %idx1 = arith.addi %i, %eui : index
      %v0 = memref.load %f[%idx0] : memref<260xf64>
      %v1 = memref.load %f[%idx1] : memref<260xf64>
      %sum = arith.addf %v0, %v1 : f64
      affine.store %sum, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @narrow_nonconst_unsigned_cast_rejected(
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: `isValidIndex` must not look through `index_castui` or `extui` of
// an `i1` (otherwise truncating `%i` to `i1` and zero-extending back would be
// misread as `%i`).

module {
  func.func @is_valid_index_i1_unsigned_cast_guard(%out: memref<4xf64>, %f: memref<4xf64>) {
    affine.for %i = 0 to 4 {
      %t = arith.index_cast %i : index to i1
      %ui = arith.index_castui %t : i1 to index
      %eu = arith.extui %t : i1 to i64
      %eui = arith.index_cast %eu : i64 to index
      %v0 = memref.load %f[%ui] : memref<4xf64>
      %v1 = memref.load %f[%eui] : memref<4xf64>
      %s = arith.addf %v0, %v1 : f64
      affine.store %s, %out[%i] : memref<4xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @is_valid_index_i1_unsigned_cast_guard(
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK:         memref.load %arg1[
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: an `affine.apply` of a sum in another index is not a valid affine
// dimension, so splitting is rejected.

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
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: an `affine.apply` with a non-affine map in another index is
// rejected.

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
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         memref.load %arg1[
// CHECK-NOT:     scf.if
// CHECK-NOT:     affine.load %arg1
// CHECK:         return

// -----

// Negative: a partly-affine conditional over a symbol (one index result counts
// as a symbol already) must not be substituted with its yields (`%i * %i`),
// guarded so LiftMemrefRead cannot lift it first.

#set = affine_set<()[s0] : (s0 - 5 >= 0)>
module {
  func.func @partly_affine_conditional(%out: memref<8xf64>, %f: memref<64xf64>, %n: index, %g: i1) {
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    affine.parallel (%i) = (0) to (8) {
      %i64 = arith.index_cast %i : index to i64
      %scale, %wide = affine.if #set()[%n] -> (index, i64) {
        affine.yield %i, %i64 : index, i64
      } else {
        affine.yield %c0, %c0_i64 : index, i64
      }
      %narrow = arith.index_cast %wide : i64 to index
      %idx = arith.muli %narrow, %scale : index
      scf.if %g {
        %v = memref.load %f[%idx] : memref<64xf64>
        affine.store %v, %out[%i] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @partly_affine_conditional(
// CHECK-NOT:     affine.load %arg1
// CHECK:         %[[IF:.+]]:2 = affine.if
// CHECK:         scf.if %arg3 {
// CHECK-NEXT:      memref.load %arg1[
// CHECK-NOT:     affine.load %arg1
// CHECK:         return
