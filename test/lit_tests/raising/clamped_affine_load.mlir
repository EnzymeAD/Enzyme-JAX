// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --arith-raise=stablehlo=true --enzyme-hlo-opt --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --split-input-file | FileCheck %s --check-prefix=RAISE

// 1. Lower clamp: maxsi(k - 1, 0) on 1D memref.
module {
  func.func @lower_clamp_maxsi(%out: memref<5xf32>, %in: memref<5xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%k) = (0) to (5) {
      %km1 = arith.subi %k, %c1 : index
      %idx = arith.maxsi %km1, %c0 : index
      %v = memref.load %in[%idx] : memref<5xf32>
      affine.store %v, %out[%k] : memref<5xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @lower_clamp_maxsi_raised
// CHECK-SAME: (%{{.+}}: tensor<5xf32>, %[[IN:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-DAG: %[[BOX:.+]] = stablehlo.slice %[[IN]] [0:4] : (tensor<5xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[EDGE:.+]] = stablehlo.slice %[[IN]] [0:1] : (tensor<5xf32>) -> tensor<1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[EDGE]], %[[BOX]], dim = 0 : (tensor<1xf32>, tensor<4xf32>) -> tensor<5xf32>
// CHECK: return %[[CAT]], %[[IN]] : tensor<5xf32>, tensor<5xf32>

// -----

// 2. Upper clamp: minsi(k + 1, 4) on 1D memref.
module {
  func.func @upper_clamp_minsi(%out: memref<5xf32>, %in: memref<5xf32>) {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    affine.parallel (%k) = (0) to (5) {
      %kp1 = arith.addi %k, %c1 : index
      %idx = arith.minsi %kp1, %c4 : index
      %v = memref.load %in[%idx] : memref<5xf32>
      affine.store %v, %out[%k] : memref<5xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @upper_clamp_minsi_raised
// CHECK-SAME: (%{{.+}}: tensor<5xf32>, %[[IN:.+]]: tensor<5xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-DAG: %[[BOX:.+]] = stablehlo.slice %[[IN]] [1:5] : (tensor<5xf32>) -> tensor<4xf32>
// CHECK-DAG: %[[EDGE:.+]] = stablehlo.slice %[[IN]] [4:5] : (tensor<5xf32>) -> tensor<1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %[[BOX]], %[[EDGE]], dim = 0 : (tensor<4xf32>, tensor<1xf32>) -> tensor<5xf32>
// CHECK: return %[[CAT]], %[[IN]] : tensor<5xf32>, tensor<5xf32>

// -----

// 3. Double clamp: minsi(maxsi(k - 2, 1), 3) -> [1, 1, 1, 1, 2, 3, 3, 3]
// (repeat counts > 1 on both ends).
module {
  func.func @double_clamp(%out: memref<8xf32>, %in: memref<6xf32>) {
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    affine.parallel (%k) = (0) to (8) {
      %km2 = arith.subi %k, %c2 : index
      %lo = arith.maxsi %km2, %c1 : index
      %idx = arith.minsi %lo, %c3 : index
      %v = memref.load %in[%idx] : memref<6xf32>
      affine.store %v, %out[%k] : memref<8xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @double_clamp_raised
// CHECK-SAME: (%{{.+}}: tensor<8xf32>, %[[IN:.+]]: tensor<6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-DAG: %[[LO:.+]] = stablehlo.slice %[[IN]] [1:2] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK-DAG: %[[HI:.+]] = stablehlo.slice %[[IN]] [3:4] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: return %[[CAT]], %[[IN]]

// -----

// 4. Inverted bounds: min(max(k, 4), 2) -> constant 2 everywhere, and
// max(min(k, 2), 4) -> constant 4 everywhere.
module {
  func.func @inverted_bounds(%out1: memref<5xf32>, %out2: memref<5xf32>, %in: memref<6xf32>) {
    %c2 = arith.constant 2 : index
    %c4 = arith.constant 4 : index
    affine.parallel (%k) = (0) to (5) {
      %a = arith.maxsi %k, %c4 : index
      %b = arith.minsi %a, %c2 : index
      %v1 = memref.load %in[%b] : memref<6xf32>
      affine.store %v1, %out1[%k] : memref<5xf32>

      %c = arith.minsi %k, %c2 : index
      %d = arith.maxsi %c, %c4 : index
      %v2 = memref.load %in[%d] : memref<6xf32>
      affine.store %v2, %out2[%k] : memref<5xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @inverted_bounds_raised
// CHECK-SAME: (%{{.+}}: tensor<5xf32>, %{{.+}}: tensor<5xf32>, %[[IN:.+]]: tensor<6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-DAG: %[[S2:.+]] = stablehlo.slice %[[IN]] [2:3] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK-DAG: %[[S4:.+]] = stablehlo.slice %[[IN]] [4:5] : (tensor<6xf32>) -> tensor<1xf32>
// CHECK-DAG: %[[B2:.+]] = stablehlo.broadcast_in_dim %[[S2]], dims = [0] : (tensor<1xf32>) -> tensor<5xf32>
// CHECK-DAG: %[[B4:.+]] = stablehlo.broadcast_in_dim %[[S4]], dims = [0] : (tensor<1xf32>) -> tensor<5xf32>
// CHECK: return %[[B2]], %[[B4]], %[[IN]]

// -----

// 5. Select + cmpi boundary forms: (k == 0 ? 0 : k - 1) and (k == 4 ? 4 : k + 1).
module {
  func.func @select_boundary(%out1: memref<5xf32>, %out2: memref<5xf32>, %in: memref<5xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    affine.parallel (%k) = (0) to (5) {
      %is0 = arith.cmpi eq, %k, %c0 : index
      %km1 = arith.subi %k, %c1 : index
      %i1 = arith.select %is0, %c0, %km1 : index
      %v1 = memref.load %in[%i1] : memref<5xf32>
      affine.store %v1, %out1[%k] : memref<5xf32>

      %is4 = arith.cmpi eq, %k, %c4 : index
      %kp1 = arith.addi %k, %c1 : index
      %i2 = arith.select %is4, %c4, %kp1 : index
      %v2 = memref.load %in[%i2] : memref<5xf32>
      affine.store %v2, %out2[%k] : memref<5xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @select_boundary_raised(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: return

// -----

// 6. Breeze sedimentation 3D delinearized divui/remui pattern (both maxui lower
// clamp and minsi upper clamp on major axis 0, plus minor-axis clamp on axis 2).
#map_ji = affine_map<(d0, d1) -> (d0 * 14 + d1 + 30)>
module {
  func.func @breeze_delinearized_3d(%out_lo: memref<4x8x8xf32>,
                                    %out_hi: memref<4x8x8xf32>,
                                    %out_minor: memref<4x8x8xf32>,
                                    %T: memref<8x14x14xf32>) {
    %c1_i64 = arith.constant 1 : i64
    %c2_i64 = arith.constant 2 : i64
    %c4_i64 = arith.constant 4 : i64
    %c196_i64 = arith.constant 196 : i64
    %c14 = arith.constant 14 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%k, %j, %i) = (0, 0, 0) to (4, 8, 8) {
      // Lower clamp: T[max(k, 1) + 1, j + 2, i + 2] -> k_idx = [2, 2, 3, 4]
      %k_i64 = arith.index_castui %k : index to i64
      %k_lo = arith.maxui %k_i64, %c1_i64 : i64
      %k_lo_off = arith.addi %k_lo, %c1_i64 : i64
      %k_lo_lin = arith.muli %k_lo_off, %c196_i64 : i64
      %k_lo_idx = arith.index_cast %k_lo_lin : i64 to index
      %ji_lin = affine.apply #map_ji(%j, %i)
      %lin1 = arith.addi %ji_lin, %k_lo_idx : index
      %i1 = arith.remui %lin1, %c14 : index
      %q1 = arith.divui %lin1, %c14 : index
      %j1 = arith.remui %q1, %c14 : index
      %k1 = arith.divui %q1, %c14 : index
      %v1 = memref.load %T[%k1, %j1, %i1] : memref<8x14x14xf32>
      affine.store %v1, %out_lo[%k, %j, %i] : memref<4x8x8xf32>

      // Upper clamp: T[min(k + 2, 4) + 1, j + 2, i + 2] -> k_idx = [3, 4, 5, 5]
      %kp2 = arith.addi %k, %c2 : index
      %kp2_i64 = arith.index_castui %kp2 : index to i64
      %k_hi = arith.minsi %kp2_i64, %c4_i64 : i64
      %k_hi_off = arith.addi %k_hi, %c1_i64 : i64
      %k_hi_lin = arith.muli %k_hi_off, %c196_i64 : i64
      %k_hi_idx = arith.index_cast %k_hi_lin : i64 to index
      %lin2 = arith.addi %ji_lin, %k_hi_idx : index
      %i2 = arith.remui %lin2, %c14 : index
      %q2 = arith.divui %lin2, %c14 : index
      %j2 = arith.remui %q2, %c14 : index
      %k2 = arith.divui %q2, %c14 : index
      %v2 = memref.load %T[%k2, %j2, %i2] : memref<8x14x14xf32>
      affine.store %v2, %out_hi[%k, %j, %i] : memref<4x8x8xf32>

      // Minor-dim clamp on axis 2: T[k + 2, j + 2, max(i + 1, 2)]
      %k_m = arith.addi %k, %c2 : index
      %j_m = arith.addi %j, %c2 : index
      %ip1 = arith.addi %i, %c1 : index
      %i_m = arith.maxsi %ip1, %c2 : index
      %v3 = memref.load %T[%k_m, %j_m, %i_m] : memref<8x14x14xf32>
      affine.store %v3, %out_minor[%k, %j, %i] : memref<4x8x8xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @breeze_delinearized_3d_raised
// CHECK-SAME: (%{{.+}}: tensor<4x8x8xf32>, %{{.+}}: tensor<4x8x8xf32>, %{{.+}}: tensor<4x8x8xf32>, %[[IN:.+]]: tensor<8x14x14xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-DAG: %[[LO_MID:.+]] = stablehlo.slice %[[IN]] [2:5, 2:10, 2:10] : (tensor<8x14x14xf32>) -> tensor<3x8x8xf32>
// CHECK-DAG: %[[LO_EDGE:.+]] = stablehlo.slice %[[IN]] [2:3, 2:10, 2:10] : (tensor<8x14x14xf32>) -> tensor<1x8x8xf32>
// CHECK-DAG: %[[HI_MID:.+]] = stablehlo.slice %[[IN]] [3:6, 2:10, 2:10] : (tensor<8x14x14xf32>) -> tensor<3x8x8xf32>
// CHECK-DAG: %[[HI_EDGE:.+]] = stablehlo.slice %[[IN]] [5:6, 2:10, 2:10] : (tensor<8x14x14xf32>) -> tensor<1x8x8xf32>
// CHECK-DAG: %[[MIN_MID:.+]] = stablehlo.slice %[[IN]] [2:6, 2:10, 2:9] : (tensor<8x14x14xf32>) -> tensor<4x8x7xf32>
// CHECK-DAG: %[[MIN_EDGE:.+]] = stablehlo.slice %[[IN]] [2:6, 2:10, 2:3] : (tensor<8x14x14xf32>) -> tensor<4x8x1xf32>
// CHECK-DAG: %[[LO_CAT:.+]] = stablehlo.concatenate %[[LO_EDGE]], %[[LO_MID]], dim = 0 : (tensor<1x8x8xf32>, tensor<3x8x8xf32>) -> tensor<4x8x8xf32>
// CHECK-DAG: %[[HI_CAT:.+]] = stablehlo.concatenate %[[HI_MID]], %[[HI_EDGE]], dim = 0 : (tensor<3x8x8xf32>, tensor<1x8x8xf32>) -> tensor<4x8x8xf32>
// CHECK-DAG: %[[MIN_CAT:.+]] = stablehlo.concatenate %[[MIN_EDGE]], %[[MIN_MID]], dim = 2 : (tensor<4x8x1xf32>, tensor<4x8x7xf32>) -> tensor<4x8x8xf32>
// CHECK: return %[[LO_CAT]], %[[HI_CAT]], %[[MIN_CAT]], %[[IN]]

// -----

// 7. Multi-axis simultaneous clamp + transposed IV order: A[min(j + 1, 3), max(i - 1, 0)].
module {
  func.func @multi_axis_transposed(%out: memref<4x4xf32>, %in: memref<4x4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    affine.parallel (%i, %j) = (0, 0) to (4, 4) {
      %im1 = arith.subi %i, %c1 : index
      %ci = arith.maxsi %im1, %c0 : index
      %jp1 = arith.addi %j, %c1 : index
      %cj = arith.minsi %jp1, %c3 : index
      %v = memref.load %in[%cj, %ci] : memref<4x4xf32>
      affine.store %v, %out[%i, %j] : memref<4x4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @multi_axis_transposed_raised(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.concatenate
// CHECK: stablehlo.transpose {{.*}}, dims = [1, 0]
// CHECK: return

// -----

// 8. Negative stride and non-unit stride with clamps:
//   f(k) = max(5 - k, 2) -> [5, 4, 3, 2, 2, 2]
//   g(k) = min(max(2*k - 1, 0), 5) -> [0, 1, 3, 5, 5, 5]
module {
  func.func @neg_and_strided(%out1: memref<6xf32>, %out2: memref<6xf32>, %in: memref<7xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c5 = arith.constant 5 : index
    affine.parallel (%k) = (0) to (6) {
      %neg = arith.subi %c5, %k : index
      %i1 = arith.maxsi %neg, %c2 : index
      %v1 = memref.load %in[%i1] : memref<7xf32>
      affine.store %v1, %out1[%k] : memref<6xf32>

      %k2 = arith.muli %k, %c2 : index
      %k2m1 = arith.subi %k2, %c1 : index
      %lo = arith.maxsi %k2m1, %c0 : index
      %i2 = arith.minsi %lo, %c5 : index
      %v2 = memref.load %in[%i2] : memref<7xf32>
      affine.store %v2, %out2[%k] : memref<6xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @neg_and_strided_raised
// CHECK-SAME: (%{{.+}}: tensor<6xf32>, %{{.+}}: tensor<6xf32>, %[[IN:.+]]: tensor<7xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.reverse
// CHECK: stablehlo.slice %[[IN]] [1:6:2]
// CHECK: return

// -----

// 9. Redundant clamp: maxsi(k, 0) on k in [0, 5) lowers to pure slice (no concat, no gather).
module {
  func.func @redundant_clamp(%out: memref<5xf32>, %in: memref<8xf32>) {
    %c0 = arith.constant 0 : index
    affine.parallel (%k) = (0) to (5) {
      %idx = arith.maxsi %k, %c0 : index
      %v = memref.load %in[%idx] : memref<8xf32>
      affine.store %v, %out[%k] : memref<5xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @redundant_clamp_raised
// CHECK-SAME: (%{{.+}}: tensor<5xf32>, %[[IN:.+]]: tensor<8xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK-NOT: stablehlo.concatenate
// CHECK: %[[SLICE:.+]] = stablehlo.slice %[[IN]] [0:5] : (tensor<8xf32>) -> tensor<5xf32>
// CHECK: return %[[SLICE]], %[[IN]]

// -----

// Out-of-bounds clamp (lowerBound >= dimSize) must fall back to gather.
module {
  func.func @negative_oob_clamp(%out: memref<4xf32>, %in: memref<4xf32>) {
    %c5 = arith.constant 5 : index
    affine.parallel (%k) = (0) to (4) {
      %idx = arith.maxsi %k, %c5 : index
      %v = memref.load %in[%idx] : memref<4xf32>
      affine.store %v, %out[%k] : memref<4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @negative_oob_clamp_raised(
// CHECK: stablehlo.gather

// -----

// Diagonal repeated IV A[max(i - 1, 0), i] is non-separable and must fall back
// to gather.
module {
  func.func @negative_diagonal_iv(%out: memref<4xf32>, %in: memref<4x4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%i) = (0) to (4) {
      %im1 = arith.subi %i, %c1 : index
      %ci = arith.maxsi %im1, %c0 : index
      %v = memref.load %in[%ci, %i] : memref<4x4xf32>
      affine.store %v, %out[%i] : memref<4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @negative_diagonal_iv_raised(
// CHECK: stablehlo.gather

// -----

// Runtime clamp bound cannot lower to static slice/concatenate and must fall
// back to gather.
module {
  func.func @negative_dynamic_bound(%out: memref<4xf32>, %in: memref<4xf32>, %lo_mem: memref<1xi64>) {
    affine.parallel (%i) = (0) to (4) {
      %lo_i64 = affine.load %lo_mem[0] : memref<1xi64>
      %lo = arith.index_cast %lo_i64 : i64 to index
      %idx = arith.maxsi %i, %lo : index
      %v = memref.load %in[%idx] : memref<4xf32>
      affine.store %v, %out[%i] : memref<4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @negative_dynamic_bound_raised(
// CHECK: stablehlo.gather

// -----

// Single-axis shli + unsigned select compare (ult) + divsi/remsi raises cleanly.
module {
  func.func @shift_and_unsigned_select_1d(%out: memref<4x2xf32>, %in: memref<2x6xf32>) {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    affine.parallel (%k, %j) = (0, 0) to (4, 2) {
      %lt = arith.cmpi ult, %k, %c1 : index
      %k_clamped = arith.select %lt, %c1, %k : index
      %shl = arith.shli %k_clamped, %c1 : index
      %col = arith.minsi %shl, %c4 : index
      %lin = arith.muli %j, %c6 : index
      %total = arith.addi %lin, %col : index
      %row = arith.divsi %total, %c6 : index
      %rem = arith.remsi %total, %c6 : index
      %v = memref.load %in[%row, %rem] : memref<2x6xf32>
      affine.store %v, %out[%k, %j] : memref<4x2xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @shift_and_unsigned_select_1d_raised
// CHECK-SAME: (%{{.+}}: tensor<4x2xf32>, %[[IN:.+]]: tensor<2x6xf32>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[CAT:.+]] = stablehlo.concatenate
// CHECK: %[[TRANS:.+]] = stablehlo.transpose %[[CAT]], dims = [1, 0] : (tensor<2x4xf32>) -> tensor<4x2xf32>
// CHECK: return %[[TRANS]], %[[IN]] : tensor<4x2xf32>, tensor<2x6xf32>

// -----

// Unsigned maxui on a potentially negative signed value (k - 1 wraps at 0)
// must fall back to gather.
module {
  func.func @negative_maxui_negative_operand(%out: memref<4xf32>, %in: memref<4xf32>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.parallel (%k) = (0) to (4) {
      %km1 = arith.subi %k, %c1 : index
      %idx = arith.maxui %km1, %c0 : index
      %v = memref.load %in[%idx] : memref<4xf32>
      affine.store %v, %out[%k] : memref<4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @negative_maxui_negative_operand_raised(
// CHECK: stablehlo.gather

// -----

// Shift by >= bitwidth on i8 is MLIR poison even when the clamped LHS is 0, so
// affine-to-StableHLO raising must not fold it into a clamped slice load.
module {
  func.func @negative_shli_overshift_i8(%out: memref<4xf32>, %in: memref<4xf32>) {
    %c0_i8 = arith.constant 0 : i8
    %c8_i8 = arith.constant 8 : i8
    %c1 = arith.constant 1 : index
    affine.parallel (%k) = (0) to (4) {
      %k_i8 = arith.index_cast %k : index to i8
      %zero = arith.minsi %k_i8, %c0_i8 : i8
      %shl = arith.shli %zero, %c8_i8 : i8
      %shl_idx = arith.index_cast %shl : i8 to index
      %idx = arith.maxsi %shl_idx, %c1 : index
      %v = memref.load %in[%idx] : memref<4xf32>
      affine.store %v, %out[%k] : memref<4xf32>
    }
    return
  }
}

// CHECK-LABEL: func.func private @negative_shli_overshift_i8_raised(
// RAISE-LABEL: func.func private @negative_shli_overshift_i8_raised(
// RAISE: arith.shli
// RAISE: stablehlo.gather

