// RUN: stablehlo-translate %s --interpret
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dead_dus_write_elim" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret

// Semantic equivalence checks via stablehlo-translate --interpret for positive
// (optimized) and negative (must-preserve) dead DUS elimination cases.

func.func private @subsumption_and_side_slice(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u2: tensor<2x1xf32>, %u3: tensor<1x2xf32>)
    -> (tensor<4x4xf32>, tensor<2x2xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %side = stablehlo.slice %d2 [1:3, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d3, %side : tensor<4x4xf32>, tensor<2x2xf32>
}

func.func private @multi_user_dead_dus(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u3: tensor<1x2xf32>)
    -> (tensor<4x4xf32>, tensor<2x2xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %side = stablehlo.slice %d1 [1:3, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u3, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d2, %side : tensor<4x4xf32>, tensor<2x2xf32>
}

func.func private @corner_read_must_preserve(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u2: tensor<2x1xf32>, %u3: tensor<1x2xf32>)
    -> (tensor<4x4xf32>, tensor<2x2xf32>) {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %corner = stablehlo.slice %d2 [0:2, 0:2] : (tensor<4x4xf32>) -> tensor<2x2xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d3, %corner : tensor<4x4xf32>, tensor<2x2xf32>
}

// Uses 100 : ui8 (<= 127) because stablehlo-translate's reference evalIndex
// sign-extends ui8; MSB-set 200 : ui8 clamping is verified in dus_halo_dedup.mlir.
func.func private @unsigned_clamped_overwritten(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u2: tensor<1x2xf32>) -> tensor<4x4xf32> {
  %c100 = stablehlo.constant dense<100> : tensor<ui8>
  %c3 = stablehlo.constant dense<3> : tensor<ui8>
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c100, %c0 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c3, %c0 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<4x4xf32>
  return %d2 : tensor<4x4xf32>
}

func.func private @unsigned_clamped_disjoint(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u2: tensor<1x2xf32>) -> tensor<4x4xf32> {
  %c100 = stablehlo.constant dense<100> : tensor<ui8>
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c100, %c0 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c0, %c0 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<4x4xf32>
  return %d2 : tensor<4x4xf32>
}

func.func private @union_cover_right_trim(
    %base: tensor<4x4xf32>, %u1: tensor<4x1xf32>, %u_hi: tensor<2x1xf32>, %u_lo: tensor<2x1xf32>)
    -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c0, %c0 : (tensor<4x4xf32>, tensor<4x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u_hi, %c2, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u_lo, %c0, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d3 : tensor<4x4xf32>
}

func.func private @while_body_dead_dus(
    %base: tensor<4x4xf32>, %u1: tensor<1x2xf32>, %u2: tensor<2x1xf32>, %u3: tensor<1x2xf32>)
    -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %res:2 = stablehlo.while(%i = %c0, %state = %base) : tensor<i32>, tensor<4x4xf32>
  cond {
    %cond = stablehlo.compare LT, %i, %c2 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %state, %u1, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
    %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c0, %c1 : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %d3 : tensor<i32>, tensor<4x4xf32>
  }
  return %res#1 : tensor<4x4xf32>
}

func.func private @middle_hole_then_ends(
    %base: tensor<4x4xf32>, %u_all: tensor<4x1xf32>, %u_mid: tensor<2x1xf32>,
    %u_lo: tensor<1x1xf32>, %u_hi: tensor<1x1xf32>) -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d0 = stablehlo.dynamic_update_slice %base, %u_all, %c0, %c0 : (tensor<4x4xf32>, tensor<4x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d1 = stablehlo.dynamic_update_slice %d0, %u_mid, %c1, %c0 : (tensor<4x4xf32>, tensor<2x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u_lo, %c0, %c0 : (tensor<4x4xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u_hi, %c3, %c0 : (tensor<4x4xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d3 : tensor<4x4xf32>
}

func.func private @quadrant_cover_2d(
    %base: tensor<4x4xf32>, %u_all: tensor<4x4xf32>, %q00: tensor<2x2xf32>,
    %q01: tensor<2x2xf32>, %q10: tensor<2x2xf32>, %q11: tensor<2x2xf32>)
    -> tensor<4x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d0 = stablehlo.dynamic_update_slice %base, %u_all, %c0, %c0 : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d1 = stablehlo.dynamic_update_slice %d0, %q00, %c0, %c0 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %q01, %c0, %c2 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %q10, %c2, %c0 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %q11, %c2, %c2 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  return %d4 : tensor<4x4xf32>
}

func.func @main() {
  %base2 = stablehlo.constant dense<[
    [1.0,  2.0,  3.0,  4.0],
    [5.0,  6.0,  7.0,  8.0],
    [9.0,  10.0, 11.0, 12.0],
    [13.0, 14.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  %u1 = stablehlo.constant dense<[[100.0, 200.0]]> : tensor<1x2xf32>
  %u2 = stablehlo.constant dense<[[300.0], [400.0]]> : tensor<2x1xf32>
  %u3 = stablehlo.constant dense<[[500.0, 600.0]]> : tensor<1x2xf32>

  // Transitive subsumption with disjoint side slice.
  %sub_res, %sub_side = func.call @subsumption_and_side_slice(%base2, %u1, %u2, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<2x1xf32>, tensor<1x2xf32>) -> (tensor<4x4xf32>, tensor<2x2xf32>)
  %exp_sub_res = stablehlo.constant dense<[
    [1.0,   500.0, 600.0, 4.0],
    [300.0, 6.0,   7.0,   8.0],
    [400.0, 10.0,  11.0,  12.0],
    [13.0,  14.0,  15.0,  16.0]
  ]> : tensor<4x4xf32>
  %exp_sub_side = stablehlo.constant dense<[
    [300.0, 6.0],
    [400.0, 10.0]
  ]> : tensor<2x2xf32>
  check.expect_eq %sub_res, %exp_sub_res : tensor<4x4xf32>
  check.expect_eq %sub_side, %exp_sub_side : tensor<2x2xf32>

  // Multi-user dead DUS (disjoint slice + covering DUS).
  %mu_res, %mu_side = func.call @multi_user_dead_dus(%base2, %u1, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> (tensor<4x4xf32>, tensor<2x2xf32>)
  %exp_mu_res = stablehlo.constant dense<[
    [1.0,  500.0, 600.0, 4.0],
    [5.0,  6.0,   7.0,   8.0],
    [9.0,  10.0,  11.0,  12.0],
    [13.0, 14.0,  15.0,  16.0]
  ]> : tensor<4x4xf32>
  %exp_mu_side = stablehlo.constant dense<[
    [5.0, 6.0],
    [9.0, 10.0]
  ]> : tensor<2x2xf32>
  check.expect_eq %mu_res, %exp_mu_res : tensor<4x4xf32>
  check.expect_eq %mu_side, %exp_mu_side : tensor<2x2xf32>

  // Corner read must preserve %u1 value (100.0) in corner.
  %cor_res, %cor_slice = func.call @corner_read_must_preserve(%base2, %u1, %u2, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<2x1xf32>, tensor<1x2xf32>) -> (tensor<4x4xf32>, tensor<2x2xf32>)
  %exp_cor_slice = stablehlo.constant dense<[
    [1.0,   100.0],
    [300.0, 6.0]
  ]> : tensor<2x2xf32>
  check.expect_eq %cor_res, %exp_sub_res : tensor<4x4xf32>
  check.expect_eq %cor_slice, %exp_cor_slice : tensor<2x2xf32>

  // Unsigned start index 100 : ui8 clamps to row 3, overwritten by row 3.
  %u_over = func.call @unsigned_clamped_overwritten(%base2, %u1, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<4x4xf32>
  %exp_u_over = stablehlo.constant dense<[
    [1.0,   2.0,   3.0,  4.0],
    [5.0,   6.0,   7.0,  8.0],
    [9.0,   10.0,  11.0, 12.0],
    [500.0, 600.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %u_over, %exp_u_over : tensor<4x4xf32>

  // Unsigned start index 100 : ui8 clamps to row 3, disjoint from row 0.
  %u_disj = func.call @unsigned_clamped_disjoint(%base2, %u1, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<4x4xf32>
  %exp_u_disj = stablehlo.constant dense<[
    [500.0, 600.0, 3.0,  4.0],
    [5.0,   6.0,   7.0,  8.0],
    [9.0,   10.0,  11.0, 12.0],
    [100.0, 200.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %u_disj, %exp_u_disj : tensor<4x4xf32>

  // Right-end union cover trim.
  %col_all = stablehlo.constant dense<[[11.0], [22.0], [33.0], [44.0]]> : tensor<4x1xf32>
  %col_hi = stablehlo.constant dense<[[77.0], [88.0]]> : tensor<2x1xf32>
  %col_lo = stablehlo.constant dense<[[55.0], [66.0]]> : tensor<2x1xf32>
  %rt_res = func.call @union_cover_right_trim(%base2, %col_all, %col_hi, %col_lo)
      : (tensor<4x4xf32>, tensor<4x1xf32>, tensor<2x1xf32>, tensor<2x1xf32>) -> tensor<4x4xf32>
  %exp_rt_res = stablehlo.constant dense<[
    [55.0, 2.0,  3.0,  4.0],
    [66.0, 6.0,  7.0,  8.0],
    [77.0, 10.0, 11.0, 12.0],
    [88.0, 14.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %rt_res, %exp_rt_res : tensor<4x4xf32>

  // Dead DUS inside stablehlo.while body.
  %wh_res = func.call @while_body_dead_dus(%base2, %u1, %u2, %u3)
      : (tensor<4x4xf32>, tensor<1x2xf32>, tensor<2x1xf32>, tensor<1x2xf32>) -> tensor<4x4xf32>
  check.expect_eq %wh_res, %exp_sub_res : tensor<4x4xf32>

  // Middle-hole cover followed by both ends.
  %m_mid = stablehlo.constant dense<[[21.0], [31.0]]> : tensor<2x1xf32>
  %m_lo = stablehlo.constant dense<[[12.0]]> : tensor<1x1xf32>
  %m_hi = stablehlo.constant dense<[[42.0]]> : tensor<1x1xf32>
  %mh_res = func.call @middle_hole_then_ends(%base2, %col_all, %m_mid, %m_lo, %m_hi)
      : (tensor<4x4xf32>, tensor<4x1xf32>, tensor<2x1xf32>, tensor<1x1xf32>, tensor<1x1xf32>) -> tensor<4x4xf32>
  %exp_mh_res = stablehlo.constant dense<[
    [12.0, 2.0,  3.0,  4.0],
    [21.0, 6.0,  7.0,  8.0],
    [31.0, 10.0, 11.0, 12.0],
    [42.0, 14.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %mh_res, %exp_mh_res : tensor<4x4xf32>

  // Full 2D 4x4 write covered by four 2x2 quadrants.
  %q_all = stablehlo.constant dense<999.0> : tensor<4x4xf32>
  %q00 = stablehlo.constant dense<[[1.0, 2.0], [3.0, 4.0]]> : tensor<2x2xf32>
  %q01 = stablehlo.constant dense<[[5.0, 6.0], [7.0, 8.0]]> : tensor<2x2xf32>
  %q10 = stablehlo.constant dense<[[9.0, 10.0], [11.0, 12.0]]> : tensor<2x2xf32>
  %q11 = stablehlo.constant dense<[[13.0, 14.0], [15.0, 16.0]]> : tensor<2x2xf32>
  %q_res = func.call @quadrant_cover_2d(%base2, %q_all, %q00, %q01, %q10, %q11)
      : (tensor<4x4xf32>, tensor<4x4xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x4xf32>
  %exp_q_res = stablehlo.constant dense<[
    [1.0,  2.0,  5.0,  6.0],
    [3.0,  4.0,  7.0,  8.0],
    [9.0,  10.0, 13.0, 14.0],
    [11.0, 12.0, 15.0, 16.0]
  ]> : tensor<4x4xf32>
  check.expect_eq %q_res, %exp_q_res : tensor<4x4xf32>

  return
}
