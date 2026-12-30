// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo --canonicalize --arith-raise=stablehlo=true --enzyme-hlo-opt --enzyme-wrap="infn=breeze_sed_raised outfn=breeze_sed_rev retTys=enzyme_active,enzyme_const argTys=enzyme_const,enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise=stablehlo=true --enzyme-hlo-opt | FileCheck %s

// End-to-end raising + reverse-mode AD of Breeze's delinearized 3D
// sedimentation stencil: T[i, j, max(k - 1, 1)] - T[i, j, min(k + 1, Nz)].
// Must emit ZERO stablehlo.gather and ZERO stablehlo.scatter in both forward
// and reverse mode!
#map_ji = affine_map<(d0, d1) -> (d0 * 14 + d1 + 30)>

module {
  func.func @breeze_sed(%out: memref<4x8x8xf32>, %T: memref<8x14x14xf32>) {
    %c1_i64 = arith.constant 1 : i64
    %c4_i64 = arith.constant 4 : i64
    %c196_i64 = arith.constant 196 : i64
    %c14 = arith.constant 14 : index
    %c2 = arith.constant 2 : index
    affine.parallel (%k, %j, %i) = (0, 0, 0) to (4, 8, 8) {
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
      %v_lo = memref.load %T[%k1, %j1, %i1] : memref<8x14x14xf32>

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
      %v_hi = memref.load %T[%k2, %j2, %i2] : memref<8x14x14xf32>

      %diff = arith.subf %v_lo, %v_hi : f32
      affine.store %diff, %out[%k, %j, %i] : memref<4x8x8xf32>
    }
    return
  }
}

// CHECK-NOT: stablehlo.gather
// CHECK-NOT: stablehlo.scatter
// CHECK-LABEL: func.func private @breeze_sed_rev(
// CHECK-NOT: stablehlo.gather
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.pad
// CHECK: return
