// RUN: enzymexlamlir-opt %s --affine-cfg --canonicalize --cse --split-input-file | FileCheck %s --check-prefix=AFFINE
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt --split-input-file | FileCheck %s --check-prefix=HLO

func.func @arith_signed(%x: i64) -> i64 {
  %c40 = arith.constant 40 : i64
  %rem = arith.remsi %x, %c40 : i64
  %div = arith.divsi %x, %c40 : i64
  %mul = arith.muli %div, %c40 : i64
  %sum = arith.addi %rem, %mul : i64
  return %sum : i64
}

// AFFINE-LABEL: func.func @arith_signed(
// AFFINE-SAME: %[[X:.*]]: i64) -> i64
// AFFINE-NEXT: return %[[X]] : i64

// -----

func.func @arith_unsigned_commuted(%x: i64, %d: i64) -> i64 {
  %rem = arith.remui %x, %d : i64
  %div = arith.divui %x, %d : i64
  %mul = arith.muli %d, %div : i64
  %sum = arith.addi %mul, %rem : i64
  return %sum : i64
}

// AFFINE-LABEL: func.func @arith_unsigned_commuted(
// AFFINE-SAME: %[[X:.*]]: i64, %[[D:.*]]: i64) -> i64
// AFFINE-NEXT: return %[[X]] : i64

// -----

// Exact pattern emitted by GESMExchange decode + re-linearization.
func.func @arith_index_cast_signed(%x: i64) -> index {
  %c40 = arith.constant 40 : i64
  %rem = arith.remsi %x, %c40 : i64
  %div = arith.divsi %x, %c40 : i64
  %mul = arith.muli %div, %c40 : i64
  %c1 = arith.index_cast %rem : i64 to index
  %c2 = arith.index_cast %mul : i64 to index
  %sum = arith.addi %c1, %c2 : index
  return %sum : index
}

// AFFINE-LABEL: func.func @arith_index_cast_signed(
// AFFINE-SAME: %[[X:.*]]: i64) -> index
// AFFINE-NEXT: %[[CAST:.*]] = arith.index_cast %[[X]] : i64 to index
// AFFINE-NEXT: return %[[CAST]] : index

// -----

func.func @arith_index_castui_unsigned(%x: i16) -> index {
  %c40 = arith.constant 40 : i16
  %rem = arith.remui %x, %c40 : i16
  %div = arith.divui %x, %c40 : i16
  %mul = arith.muli %div, %c40 : i16
  %c1 = arith.index_castui %rem : i16 to index
  %c2 = arith.index_castui %mul : i16 to index
  %sum = arith.addi %c1, %c2 : index
  return %sum : index
}

// AFFINE-LABEL: func.func @arith_index_castui_unsigned(
// AFFINE-SAME: %[[X:.*]]: i16) -> index
// AFFINE-NEXT: %[[CAST:.*]] = arith.index_castui %[[X]] : i16 to index
// AFFINE-NEXT: return %[[CAST]] : index

// -----

// Mismatched signedness (remsi/divsi widened via index_castui) must not fold.
func.func @arith_mismatched_cast_bails(%x: i16) -> index {
  %c40 = arith.constant 40 : i16
  %rem = arith.remsi %x, %c40 : i16
  %div = arith.divsi %x, %c40 : i16
  %mul = arith.muli %div, %c40 : i16
  %c1 = arith.index_castui %rem : i16 to index
  %c2 = arith.index_castui %mul : i16 to index
  %sum = arith.addi %c1, %c2 : index
  return %sum : index
}

// AFFINE-LABEL: func.func @arith_mismatched_cast_bails
// AFFINE: arith.remsi
// AFFINE: arith.divsi
// AFFINE: arith.addi

// -----

func.func @hlo_signed_const(%x: tensor<4xi64>) -> tensor<4xi64> {
  %c40 = stablehlo.constant dense<40> : tensor<4xi64>
  %rem = stablehlo.remainder %x, %c40 : tensor<4xi64>
  %div = stablehlo.divide %x, %c40 : tensor<4xi64>
  %mul = stablehlo.multiply %div, %c40 : tensor<4xi64>
  %sum = stablehlo.add %rem, %mul : tensor<4xi64>
  return %sum : tensor<4xi64>
}

// HLO-LABEL: func.func @hlo_signed_const(
// HLO-SAME: %[[X:.*]]: tensor<4xi64>) -> tensor<4xi64>
// HLO-NEXT: return %[[X]] : tensor<4xi64>

// -----

// Unsigned constants including all-ones (255 : ui8) are safe and fold.
func.func @hlo_unsigned_commuted_and_allones(%x: tensor<4xui8>) -> (tensor<4xui8>, tensor<4xui8>) {
  %c13 = stablehlo.constant dense<13> : tensor<4xui8>
  %rem = stablehlo.remainder %x, %c13 : tensor<4xui8>
  %div = stablehlo.divide %x, %c13 : tensor<4xui8>
  %mul = stablehlo.multiply %c13, %div : tensor<4xui8>
  %sum = stablehlo.add %mul, %rem : tensor<4xui8>

  %c255 = stablehlo.constant dense<255> : tensor<4xui8>
  %rem2 = stablehlo.remainder %x, %c255 : tensor<4xui8>
  %div2 = stablehlo.divide %x, %c255 : tensor<4xui8>
  %mul2 = stablehlo.multiply %div2, %c255 : tensor<4xui8>
  %sum2 = stablehlo.add %rem2, %mul2 : tensor<4xui8>
  return %sum, %sum2 : tensor<4xui8>, tensor<4xui8>
}

// HLO-LABEL: func.func @hlo_unsigned_commuted_and_allones(
// HLO-SAME: %[[X:.*]]: tensor<4xui8>) -> (tensor<4xui8>, tensor<4xui8>)
// HLO-NEXT: return %[[X]], %[[X]] : tensor<4xui8>, tensor<4xui8>

// -----

// Non-constant provably safe divisors: signed positive [1, 10], signed strictly
// below -1 [-10, -2], and unsigned positive [1, 200] all fold; signed [-10, -1]
// (may hit INT_MIN / -1) and unconstrained unsigned (may hit 0) must not fold.
func.func @hlo_dynamic_divisor_ranges(%x: tensor<4xi32>, %d: tensor<4xi32>, %ux: tensor<4xui8>, %ud: tensor<4xui8>) -> (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xui8>, tensor<4xui8>) {
  %c1 = stablehlo.constant dense<1> : tensor<4xi32>
  %c10 = stablehlo.constant dense<10> : tensor<4xi32>
  %pos = stablehlo.clamp %c1, %d, %c10 : tensor<4xi32>
  %rem_pos = stablehlo.remainder %x, %pos : tensor<4xi32>
  %div_pos = stablehlo.divide %x, %pos : tensor<4xi32>
  %mul_pos = stablehlo.multiply %div_pos, %pos : tensor<4xi32>
  %sum_pos = stablehlo.add %rem_pos, %mul_pos : tensor<4xi32>

  %cm10 = stablehlo.constant dense<-10> : tensor<4xi32>
  %cm2 = stablehlo.constant dense<-2> : tensor<4xi32>
  %neg_safe = stablehlo.clamp %cm10, %d, %cm2 : tensor<4xi32>
  %rem_neg = stablehlo.remainder %x, %neg_safe : tensor<4xi32>
  %div_neg = stablehlo.divide %x, %neg_safe : tensor<4xi32>
  %mul_neg = stablehlo.multiply %div_neg, %neg_safe : tensor<4xi32>
  %sum_neg = stablehlo.add %rem_neg, %mul_neg : tensor<4xi32>

  %cm1 = stablehlo.constant dense<-1> : tensor<4xi32>
  %neg_m1 = stablehlo.clamp %cm10, %d, %cm1 : tensor<4xi32>
  %rem_m1 = stablehlo.remainder %x, %neg_m1 : tensor<4xi32>
  %div_m1 = stablehlo.divide %x, %neg_m1 : tensor<4xi32>
  %mul_m1 = stablehlo.multiply %div_m1, %neg_m1 : tensor<4xi32>
  %sum_m1 = stablehlo.add %rem_m1, %mul_m1 : tensor<4xi32>

  %u1 = stablehlo.constant dense<1> : tensor<4xui8>
  %u200 = stablehlo.constant dense<200> : tensor<4xui8>
  %upos = stablehlo.clamp %u1, %ud, %u200 : tensor<4xui8>
  %rem_upos = stablehlo.remainder %ux, %upos : tensor<4xui8>
  %div_upos = stablehlo.divide %ux, %upos : tensor<4xui8>
  %mul_upos = stablehlo.multiply %div_upos, %upos : tensor<4xui8>
  %sum_upos = stablehlo.add %rem_upos, %mul_upos : tensor<4xui8>

  %rem_uany = stablehlo.remainder %ux, %ud : tensor<4xui8>
  %div_uany = stablehlo.divide %ux, %ud : tensor<4xui8>
  %mul_uany = stablehlo.multiply %div_uany, %ud : tensor<4xui8>
  %sum_uany = stablehlo.add %rem_uany, %mul_uany : tensor<4xui8>

  return %sum_pos, %sum_neg, %sum_m1, %sum_upos, %sum_uany : tensor<4xi32>, tensor<4xi32>, tensor<4xi32>, tensor<4xui8>, tensor<4xui8>
}

// HLO-LABEL: func.func @hlo_dynamic_divisor_ranges(
// HLO-SAME: %[[X:.*]]: tensor<4xi32>, %[[D:.*]]: tensor<4xi32>, %[[UX:.*]]: tensor<4xui8>, %[[UD:.*]]: tensor<4xui8>)
// HLO: %[[SUM_M1:.*]] = stablehlo.add {{.*}} : tensor<4xi32>
// HLO: %[[SUM_UANY:.*]] = stablehlo.add {{.*}} : tensor<4xui8>
// HLO: return %[[X]], %[[X]], %[[SUM_M1]], %[[UX]], %[[SUM_UANY]]

// -----

// Potentially zero divisor and floats must not fold.
func.func @hlo_maybe_zero_and_float_bail(%x: tensor<4xi32>, %d: tensor<4xi32>, %fx: tensor<4xf64>) -> (tensor<4xi32>, tensor<4xf64>) {
  %rem = stablehlo.remainder %x, %d : tensor<4xi32>
  %div = stablehlo.divide %x, %d : tensor<4xi32>
  %mul = stablehlo.multiply %div, %d : tensor<4xi32>
  %sum = stablehlo.add %rem, %mul : tensor<4xi32>

  %fc = stablehlo.constant dense<3.0> : tensor<4xf64>
  %frem = stablehlo.remainder %fx, %fc : tensor<4xf64>
  %fdiv = stablehlo.divide %fx, %fc : tensor<4xf64>
  %fmul = stablehlo.multiply %fdiv, %fc : tensor<4xf64>
  %fsum = stablehlo.add %frem, %fmul : tensor<4xf64>
  return %sum, %fsum : tensor<4xi32>, tensor<4xf64>
}

// HLO-LABEL: func.func @hlo_maybe_zero_and_float_bail(
// HLO-SAME: %[[X:.*]]: tensor<4xi32>, %[[D:.*]]: tensor<4xi32>, %[[FX:.*]]: tensor<4xf64>)
// HLO: stablehlo.remainder %[[X]], %[[D]]
// HLO: stablehlo.divide %[[X]], %[[D]]
// HLO: stablehlo.add
// HLO: stablehlo.remainder %[[FX]]
// HLO: stablehlo.add

// -----

// Unsigned remui/divui through signed index_cast must not fold, nor mixed
// signed/unsigned or constant zero or mismatched divisors.
func.func @arith_negative_cases(%x: i8, %y: i64) -> (index, i64, i64, i64) {
  %c60 = arith.constant 60 : i8
  %remu = arith.remui %x, %c60 : i8
  %divu = arith.divui %x, %c60 : i8
  %mulu = arith.muli %divu, %c60 : i8
  %cu1 = arith.index_cast %remu : i8 to index
  %cu2 = arith.index_cast %mulu : i8 to index
  %sum_u_signedcast = arith.addi %cu1, %cu2 : index

  %c40 = arith.constant 40 : i64
  %c41 = arith.constant 41 : i64
  %c0 = arith.constant 0 : i64
  %rems = arith.remsi %y, %c40 : i64
  %divu64 = arith.divui %y, %c40 : i64
  %mul_mix = arith.muli %divu64, %c40 : i64
  %sum_mix = arith.addi %rems, %mul_mix : i64

  %rem0 = arith.remsi %y, %c0 : i64
  %div0 = arith.divsi %y, %c0 : i64
  %mul0 = arith.muli %div0, %c0 : i64
  %sum0 = arith.addi %rem0, %mul0 : i64

  %div41 = arith.divsi %y, %c41 : i64
  %mul41 = arith.muli %div41, %c40 : i64
  %sum_mismatch = arith.addi %rems, %mul41 : i64
  return %sum_u_signedcast, %sum_mix, %sum0, %sum_mismatch : index, i64, i64, i64
}

// AFFINE-LABEL: func.func @arith_negative_cases(
// AFFINE-SAME: %[[X:.*]]: i8, %[[Y:.*]]: i64)
// AFFINE: arith.remui
// AFFINE: arith.divui
// AFFINE: arith.addi
// AFFINE: arith.remsi %[[Y]],
// AFFINE: arith.addi
// AFFINE: arith.remsi %[[Y]],
// AFFINE: arith.divsi %[[Y]],
// AFFINE: arith.addi

// -----

// Direct index type and negative signed constant divisor both fold.
func.func @arith_index_and_neg_divisor(%ix: index, %x: i64) -> (index, i64) {
  %c7 = arith.constant 7 : index
  %ri = arith.remui %ix, %c7 : index
  %di = arith.divui %ix, %c7 : index
  %mi = arith.muli %di, %c7 : index
  %si = arith.addi %ri, %mi : index

  %cm7 = arith.constant -7 : i64
  %rs = arith.remsi %x, %cm7 : i64
  %ds = arith.divsi %x, %cm7 : i64
  %ms = arith.muli %ds, %cm7 : i64
  %ss = arith.addi %rs, %ms : i64
  return %si, %ss : index, i64
}

// AFFINE-LABEL: func.func @arith_index_and_neg_divisor(
// AFFINE-SAME: %[[IX:.*]]: index, %[[X:.*]]: i64) -> (index, i64)
// AFFINE-NEXT: return %[[IX]], %[[X]] : index, i64

// -----

// Signed divisor -1 must not fold in StableHLO (INT_MIN / -1 is
// implementation-defined); non-splat safe constants fold while zero elements
// and dynamic-shaped non-constant divisors bail.
func.func @hlo_edge_cases(%x: tensor<4xi64>, %xd: tensor<?xi64>, %dd: tensor<?xi64>) -> (tensor<4xi64>, tensor<4xi64>, tensor<4xi64>, tensor<?xi64>) {
  %cm1 = stablehlo.constant dense<-1> : tensor<4xi64>
  %r1 = stablehlo.remainder %x, %cm1 : tensor<4xi64>
  %q1 = stablehlo.divide %x, %cm1 : tensor<4xi64>
  %m1 = stablehlo.multiply %q1, %cm1 : tensor<4xi64>
  %s1 = stablehlo.add %r1, %m1 : tensor<4xi64>

  %csafe = stablehlo.constant dense<[2, 3, -5, 7]> : tensor<4xi64>
  %r2 = stablehlo.remainder %x, %csafe : tensor<4xi64>
  %q2 = stablehlo.divide %x, %csafe : tensor<4xi64>
  %m2 = stablehlo.multiply %q2, %csafe : tensor<4xi64>
  %s2 = stablehlo.add %r2, %m2 : tensor<4xi64>

  %czero = stablehlo.constant dense<[2, 0, 5, 7]> : tensor<4xi64>
  %r3 = stablehlo.remainder %x, %czero : tensor<4xi64>
  %q3 = stablehlo.divide %x, %czero : tensor<4xi64>
  %m3 = stablehlo.multiply %q3, %czero : tensor<4xi64>
  %s3 = stablehlo.add %r3, %m3 : tensor<4xi64>

  %rd = stablehlo.remainder %xd, %dd : tensor<?xi64>
  %qd = stablehlo.divide %xd, %dd : tensor<?xi64>
  %md = stablehlo.multiply %qd, %dd : tensor<?xi64>
  %sd = stablehlo.add %rd, %md : tensor<?xi64>
  return %s1, %s2, %s3, %sd : tensor<4xi64>, tensor<4xi64>, tensor<4xi64>, tensor<?xi64>
}

// HLO-LABEL: func.func @hlo_edge_cases(
// HLO-SAME: %[[X:.*]]: tensor<4xi64>, %[[XD:.*]]: tensor<?xi64>, %[[DD:.*]]: tensor<?xi64>)
// HLO: %[[S1:.*]] = stablehlo.add
// HLO: %[[S3:.*]] = stablehlo.add
// HLO: %[[SD:.*]] = stablehlo.add
// HLO: return %[[S1]], %[[X]], %[[S3]], %[[SD]]

// -----

sdy.mesh @mesh = <["x"=2]>

// Mismatched sdy.sharding must not drop the add's sharding; matching folds.
func.func @hlo_sharding_guard(%x: tensor<4xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> (tensor<4xi64>, tensor<4xi64>) {
  %c40 = stablehlo.constant dense<40> : tensor<4xi64>
  %rem = stablehlo.remainder %x, %c40 : tensor<4xi64>
  %div = stablehlo.divide %x, %c40 : tensor<4xi64>
  %mul = stablehlo.multiply %div, %c40 : tensor<4xi64>
  %mismatch = stablehlo.add %rem, %mul {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : tensor<4xi64>
  %match = stablehlo.add %rem, %mul {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<4xi64>
  return %mismatch, %match : tensor<4xi64>, tensor<4xi64>
}

// HLO-LABEL: func.func @hlo_sharding_guard(
// HLO-SAME: %[[X:.*]]: tensor<4xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
// HLO: %[[MISMATCH:.*]] = stablehlo.add {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
// HLO-NEXT: return %[[MISMATCH]], %[[X]]
