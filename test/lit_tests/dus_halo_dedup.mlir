// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dead_dus_write_elim" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=ISO

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Transitive dead-write elimination across an intervening disjoint DUS and a
// disjoint side slice.
func.func @transitive_subsumption_with_disjoint_side_slice(
    %base: tensor<10x10xf32>, %u1: tensor<1x4xf32>, %u2: tensor<4x1xf32>, %u3: tensor<1x4xf32>)
    -> (tensor<10x10xf32>, tensor<4x4xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c3 : (tensor<10x10xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<10x10xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c3, %c2 : (tensor<10x10xf32>, tensor<4x1xf32>, tensor<i32>, tensor<i32>) -> tensor<10x10xf32>
  %side = stablehlo.slice %d2 [3:7, 2:6] : (tensor<10x10xf32>) -> tensor<4x4xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c2, %c3 : (tensor<10x10xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<10x10xf32>
  return %d3, %side : tensor<10x10xf32>, tensor<4x4xf32>
}

// ISO-LABEL: func.func @transitive_subsumption_with_disjoint_side_slice(
// ISO-SAME:    %[[BASE:.+]]: tensor<10x10xf32>, %[[U1:.+]]: tensor<1x4xf32>, %[[U2:.+]]: tensor<4x1xf32>, %[[U3:.+]]: tensor<1x4xf32>
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO:         %[[SIDE:.+]] = stablehlo.slice %[[D2]] [3:7, 2:6]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U3]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D3]], %[[SIDE]]

// Dead 6-DUS 3D halo chain completely overwritten after an interior update
// with no intermediate halo reads.
func.func @dead_halo_fill_overwritten_after_interior_update(
    %x: tensor<6x6x6xf32>, %new_int: tensor<4x4x4xf32>) -> tensor<6x6x6xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c5 = stablehlo.constant dense<5> : tensor<i32>

  %w1 = stablehlo.slice %x [1:5, 1:5, 1:2] : (tensor<6x6x6xf32>) -> tensor<4x4x1xf32>
  %e1 = stablehlo.slice %x [1:5, 1:5, 4:5] : (tensor<6x6x6xf32>) -> tensor<4x4x1xf32>
  %d1 = stablehlo.dynamic_update_slice %x, %w1, %c1, %c1, %c0 : (tensor<6x6x6xf32>, tensor<4x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %e1, %c1, %c1, %c5 : (tensor<6x6x6xf32>, tensor<4x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %s1 = stablehlo.slice %d2 [1:5, 1:2, 0:6] : (tensor<6x6x6xf32>) -> tensor<4x1x6xf32>
  %n1 = stablehlo.slice %d2 [1:5, 4:5, 0:6] : (tensor<6x6x6xf32>) -> tensor<4x1x6xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %s1, %c1, %c0, %c0 : (tensor<6x6x6xf32>, tensor<4x1x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %n1, %c1, %c5, %c0 : (tensor<6x6x6xf32>, tensor<4x1x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %b1 = stablehlo.slice %d4 [1:2, 0:6, 0:6] : (tensor<6x6x6xf32>) -> tensor<1x6x6xf32>
  %t1 = stablehlo.slice %d4 [4:5, 0:6, 0:6] : (tensor<6x6x6xf32>) -> tensor<1x6x6xf32>
  %d5 = stablehlo.dynamic_update_slice %d4, %b1, %c0, %c0, %c0 : (tensor<6x6x6xf32>, tensor<1x6x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d6 = stablehlo.dynamic_update_slice %d5, %t1, %c5, %c0, %c0 : (tensor<6x6x6xf32>, tensor<1x6x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>

  %di = stablehlo.dynamic_update_slice %d6, %new_int, %c1, %c1, %c1 : (tensor<6x6x6xf32>, tensor<4x4x4xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %w2 = stablehlo.slice %new_int [0:4, 0:4, 0:1] : (tensor<4x4x4xf32>) -> tensor<4x4x1xf32>
  %e2 = stablehlo.slice %new_int [0:4, 0:4, 3:4] : (tensor<4x4x4xf32>) -> tensor<4x4x1xf32>
  %d7 = stablehlo.dynamic_update_slice %di, %w2, %c1, %c1, %c0 : (tensor<6x6x6xf32>, tensor<4x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d8 = stablehlo.dynamic_update_slice %d7, %e2, %c1, %c1, %c5 : (tensor<6x6x6xf32>, tensor<4x4x1xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %s2 = stablehlo.slice %d8 [1:5, 1:2, 0:6] : (tensor<6x6x6xf32>) -> tensor<4x1x6xf32>
  %n2 = stablehlo.slice %d8 [1:5, 4:5, 0:6] : (tensor<6x6x6xf32>) -> tensor<4x1x6xf32>
  %d9 = stablehlo.dynamic_update_slice %d8, %s2, %c1, %c0, %c0 : (tensor<6x6x6xf32>, tensor<4x1x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d10 = stablehlo.dynamic_update_slice %d9, %n2, %c1, %c5, %c0 : (tensor<6x6x6xf32>, tensor<4x1x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %b2 = stablehlo.slice %d10 [1:2, 0:6, 0:6] : (tensor<6x6x6xf32>) -> tensor<1x6x6xf32>
  %t2 = stablehlo.slice %d10 [4:5, 0:6, 0:6] : (tensor<6x6x6xf32>) -> tensor<1x6x6xf32>
  %d11 = stablehlo.dynamic_update_slice %d10, %b2, %c0, %c0, %c0 : (tensor<6x6x6xf32>, tensor<1x6x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  %d12 = stablehlo.dynamic_update_slice %d11, %t2, %c5, %c0, %c0 : (tensor<6x6x6xf32>, tensor<1x6x6xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<6x6x6xf32>
  return %d12 : tensor<6x6x6xf32>
}

// All 6 DUS ops of the first halo fill vanish, leaving only %di and the 6 DUS
// ops of the second halo fill.
// ISO-LABEL: func.func @dead_halo_fill_overwritten_after_interior_update(
// ISO-SAME:    %[[X:.+]]: tensor<6x6x6xf32>, %[[NEW_INT:.+]]: tensor<4x4x4xf32>
// ISO:         %[[DI:.+]] = stablehlo.dynamic_update_slice %[[X]], %[[NEW_INT]]
// ISO:         %[[D7:.+]] = stablehlo.dynamic_update_slice %[[DI]],
// ISO:         %[[D8:.+]] = stablehlo.dynamic_update_slice %[[D7]],
// ISO:         %[[D9:.+]] = stablehlo.dynamic_update_slice %[[D8]],
// ISO:         %[[D10:.+]] = stablehlo.dynamic_update_slice %[[D9]],
// ISO:         %[[D11:.+]] = stablehlo.dynamic_update_slice %[[D10]],
// ISO:         %[[D12:.+]] = stablehlo.dynamic_update_slice %[[D11]],
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D12]]

// Multi-DUS union cover trimming from the left end of an axis.
func.func @union_cover_trim_box(%base: tensor<8x8xf32>, %u1: tensor<4x2xf32>, %u2: tensor<2x2xf32>, %u3: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_other = stablehlo.dynamic_update_slice %d1, %u2, %c0, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d_other, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c4, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d3 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @union_cover_trim_box(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<4x2xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[U3:.+]]: tensor<2x2xf32>
// ISO:         %[[OTHER:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[OTHER]], %[[U2]]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U3]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D3]]

// Multi-DUS union cover trimming from the right end of an axis.
func.func @union_cover_trim_box_right_end(%base: tensor<8x8xf32>, %u1: tensor<4x2xf32>, %u2: tensor<2x2xf32>, %u3: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u3, %c4, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d3 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @union_cover_trim_box_right_end(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<4x2xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[U3:.+]]: tensor<2x2xf32>
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U3]]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D3]]

// Dead DUS with two direct users: a disjoint side slice and a covering DUS.
func.func @dead_dus_multi_user_disjoint_slice_and_overwriter(
    %base: tensor<10x10xf32>, %u1: tensor<1x4xf32>, %u2: tensor<1x4xf32>)
    -> (tensor<10x10xf32>, tensor<4x4xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c3 : (tensor<10x10xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<10x10xf32>
  %side = stablehlo.slice %d1 [3:7, 2:6] : (tensor<10x10xf32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c3 : (tensor<10x10xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<10x10xf32>
  return %d2, %side : tensor<10x10xf32>, tensor<4x4xf32>
}

// ISO-LABEL: func.func @dead_dus_multi_user_disjoint_slice_and_overwriter(
// ISO-SAME:    %[[BASE:.+]]: tensor<10x10xf32>, %[[U1:.+]]: tensor<1x4xf32>, %[[U2:.+]]: tensor<1x4xf32>
// ISO:         %[[SIDE:.+]] = stablehlo.slice %[[BASE]] [3:7, 2:6]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]], %[[SIDE]]

// Dead DUS covered by downstream UpdateWithoutCornersOp along X-band and Y-band.
func.func @dead_dus_covered_by_update_without_corners(
    %base: tensor<8x8xf32>, %ux: tensor<2x2xf32>, %uy: tensor<2x2xf32>, %u_full: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %dx = stablehlo.dynamic_update_slice %base, %ux, %c3, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %dy = stablehlo.dynamic_update_slice %dx, %uy, %c0, %c3 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %uwc = "enzymexla.update_without_corners"(%dy, %u_full) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %uwc : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_covered_by_update_without_corners(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[UX:.+]]: tensor<2x2xf32>, %[[UY:.+]]: tensor<2x2xf32>, %[[UFULL:.+]]: tensor<8x8xf32>
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         %[[UWC:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[UFULL]])
// ISO:         return %[[UWC]]

// Intervening dynamic-start DUS between dead DUS and static overwriter.
func.func @dead_dus_across_dynamic_start_intervening_dus(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %udyn: tensor<1x1xf32>, %u2: tensor<2x2xf32>, %idx: tensor<i32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %ddyn = stablehlo.dynamic_update_slice %d1, %udyn, %idx, %c0 : (tensor<8x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %ddyn, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_across_dynamic_start_intervening_dus(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[UDYN:.+]]: tensor<1x1xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[IDX:.+]]: tensor<i32>
// ISO:         %[[DDYN:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[UDYN]], %[[IDX]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[DDYN]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Unsigned start_indices with MSB set (200 : ui8) clamp to operandDim - updateDim = 6.
func.func @dead_dus_unsigned_start_indices_clamped(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c200 = stablehlo.constant dense<200> : tensor<ui8>
  %c6 = stablehlo.constant dense<6> : tensor<ui8>
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c200, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c6, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_unsigned_start_indices_clamped(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Full-extent dimension with dynamic start index clamps to 0.
func.func @dead_dus_full_dim_dynamic_index(
    %base: tensor<8x8xf32>, %u1: tensor<2x8xf32>, %u2: tensor<2x8xf32>, %dyn: tensor<i32>)
    -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %dyn : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c0 : (tensor<8x8xf32>, tensor<2x8xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_full_dim_dynamic_index(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x8xf32>, %[[U2:.+]]: tensor<2x8xf32>, %[[DYN:.+]]: tensor<i32>
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Empty slice user does not block dead-write elimination.
func.func @dead_dus_empty_slice_user(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>)
    -> (tensor<8x8xf32>, tensor<0x2xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %empty = stablehlo.slice %d1 [2:2, 2:4] : (tensor<8x8xf32>) -> tensor<0x2xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2, %empty : tensor<8x8xf32>, tensor<0x2xf32>
}

// ISO-LABEL: func.func @dead_dus_empty_slice_user(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[EMPTY:.+]] = stablehlo.slice %[[BASE]] [2:2, 2:4]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]], %[[EMPTY]]

// Motivating main-loop shape: dead DUS inside a stablehlo.while body.
func.func @dead_dus_inside_while_body(
    %init: tensor<8x8xf32>, %u1: tensor<1x4xf32>, %u2: tensor<4x1xf32>, %u3: tensor<1x4xf32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %res:2 = stablehlo.while(%iter = %c0, %state = %init) : tensor<i32>, tensor<8x8xf32>
  cond {
    %cond = stablehlo.compare LT, %iter, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %step = stablehlo.add %state, %state : tensor<8x8xf32>
    %d1 = stablehlo.dynamic_update_slice %step, %u1, %c2, %c3 : (tensor<8x8xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c3, %c2 : (tensor<8x8xf32>, tensor<4x1xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
    %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c2, %c3 : (tensor<8x8xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
    %next = stablehlo.add %iter, %c1 : tensor<i32>
    stablehlo.return %next, %d3 : tensor<i32>, tensor<8x8xf32>
  }
  return %res#1 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_inside_while_body(
// ISO-SAME:    %[[INIT:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<1x4xf32>, %[[U2:.+]]: tensor<4x1xf32>, %[[U3:.+]]: tensor<1x4xf32>
// ISO:         %[[RES:.+]]:2 = stablehlo.while(%[[ITER:.+]] = %{{.+}}, %[[STATE:.+]] = %[[INIT]])
// ISO:         do {
// ISO:           %[[STEP:.+]] = stablehlo.add %[[STATE]], %[[STATE]]
// ISO:           %[[D2:.+]] = stablehlo.dynamic_update_slice %[[STEP]], %[[U2]]
// ISO:           %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U3]]
// ISO-NOT:       stablehlo.dynamic_update_slice
// ISO:           stablehlo.return %{{.+}}, %[[D3]]
// ISO:         }
// ISO:         return %[[RES]]#1
// CHECK-LABEL: func.func @dead_dus_inside_while_body(
// CHECK-SAME:    %[[INIT:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<1x4xf32>, %[[U2:.+]]: tensor<4x1xf32>, %[[U3:.+]]: tensor<1x4xf32>
// CHECK:         stablehlo.while
// CHECK:         do {
// CHECK:           %[[D2:.+]] = stablehlo.dynamic_update_slice %{{.+}}, %[[U2]]
// CHECK:           %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U3]]
// CHECK-NOT:       stablehlo.dynamic_update_slice
// CHECK:           stablehlo.return %{{.+}}, %[[D3]]

// Matching sdy.sharding between dead DUS and operand allows elimination.
func.func @dead_dus_compatible_sdy_sharding(
    %base: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_compatible_sdy_sharding(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Matching mhlo.sharding (both op attr and entry func-arg attr) allows elimination.
func.func @dead_dus_compatible_mhlo_sharding_op_and_arg(
    %base: tensor<8x8xf32> {mhlo.sharding = "{replicated}"},
    %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %u3: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d0 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d1 = stablehlo.dynamic_update_slice %d0, %u2, %c0, %c0 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u3, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_compatible_mhlo_sharding_op_and_arg(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[U3:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U2]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U3]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Non-entry block arguments with arg index >= func.getNumArguments() (with
// arg_attrs attached to the entry argument) must neither assert out-of-bounds
// in sdy::getSharding / func.getArgAttr nor inherit entry argument shardings.
func.func @dead_dus_non_entry_block_arg_no_crash(
    %base: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>, mhlo.sharding = "{replicated}"},
    %alt: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>, mhlo.sharding = "{devices=[2,2]<=[4]}"},
    %cond: i1)
    -> (tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<8x8xf32>, tensor<8x8xf32>) {
  %u1 = stablehlo.constant dense<1.0> : tensor<2x2xf32>
  %u2 = stablehlo.constant dense<2.0> : tensor<2x2xf32>
  %u3 = stablehlo.constant dense<3.0> : tensor<2x2xf32>
  cf.cond_br %cond, ^bb1(%u1, %u2, %u3, %base : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<8x8xf32>), ^bb1(%u2, %u3, %u1, %alt : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<8x8xf32>)
^bb1(%a: tensor<2x2xf32>, %b: tensor<2x2xf32>, %c: tensor<2x2xf32>, %non_entry_base: tensor<8x8xf32>):
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1_mhlo = stablehlo.dynamic_update_slice %non_entry_base, %a, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2_mhlo = stablehlo.dynamic_update_slice %d1_mhlo, %b, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d1_sdy = stablehlo.dynamic_update_slice %non_entry_base, %a, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2_sdy = stablehlo.dynamic_update_slice %d1_sdy, %b, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %a, %b, %c, %d2_mhlo, %d2_sdy : tensor<2x2xf32>, tensor<2x2xf32>, tensor<2x2xf32>, tensor<8x8xf32>, tensor<8x8xf32>
}

// Because %non_entry_base is not an entry block arg, its sharding is null while
// %d1_mhlo / %d1_sdy carry explicit shardings, so both are preserved without
// crashing. All 4 block arguments stay live so index 3 >= 3 entry arguments.
// ISO-LABEL: func.func @dead_dus_non_entry_block_arg_no_crash(
// ISO:       ^{{.+}}(%[[A:.+]]: tensor<2x2xf32>, %[[B:.+]]: tensor<2x2xf32>, %[[C:.+]]: tensor<2x2xf32>, %[[NEB:.+]]: tensor<8x8xf32>):
// ISO:         %[[D1M:.+]] = stablehlo.dynamic_update_slice %[[NEB]], %[[A]]
// ISO:         %[[D2M:.+]] = stablehlo.dynamic_update_slice %[[D1M]], %[[B]]
// ISO:         %[[D1S:.+]] = stablehlo.dynamic_update_slice %[[NEB]], %[[A]]
// ISO:         %[[D2S:.+]] = stablehlo.dynamic_update_slice %[[D1S]], %[[B]]
// ISO:         return %[[A]], %[[B]], %[[C]], %[[D2M]], %[[D2S]]

// Non-entry block argument with arg index < func.getNumArguments() must not
// spuriously inherit entry arg 0's matching sdy.sharding or mhlo.sharding.
func.func @negative_dead_dus_non_entry_block_arg_in_range(
    %a0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>, mhlo.sharding = "{replicated}"},
    %a1: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>, mhlo.sharding = "{devices=[2,2]<=[4]}"},
    %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %cond: i1)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  cf.cond_br %cond, ^bb1(%a1 : tensor<8x8xf32>), ^bb1(%a0 : tensor<8x8xf32>)
^bb1(%b0: tensor<8x8xf32>):
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1_sdy = stablehlo.dynamic_update_slice %b0, %u1, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2_sdy = stablehlo.dynamic_update_slice %d1_sdy, %u2, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d1_mhlo = stablehlo.dynamic_update_slice %b0, %u1, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2_mhlo = stablehlo.dynamic_update_slice %d1_mhlo, %u2, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2_sdy, %d2_mhlo : tensor<8x8xf32>, tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_dead_dus_non_entry_block_arg_in_range(
// ISO:       ^{{.+}}(%[[B0:.+]]: tensor<8x8xf32>):
// ISO:         %[[D1S:.+]] = stablehlo.dynamic_update_slice %[[B0]],
// ISO:         %[[D2S:.+]] = stablehlo.dynamic_update_slice %[[D1S]],
// ISO:         %[[D1M:.+]] = stablehlo.dynamic_update_slice %[[B0]],
// ISO:         %[[D2M:.+]] = stablehlo.dynamic_update_slice %[[D1M]],
// ISO:         return %[[D2S]], %[[D2M]]

// Multi-DUS union cover with a middle hole filled before both ends.
func.func @union_cover_middle_hole_then_ends(
    %base: tensor<8x8xf32>, %u1: tensor<4x2xf32>, %u_mid: tensor<2x2xf32>,
    %u_lo: tensor<1x2xf32>, %u_hi: tensor<1x2xf32>) -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_mid = stablehlo.dynamic_update_slice %d1, %u_mid, %c3, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_lo = stablehlo.dynamic_update_slice %d_mid, %u_lo, %c2, %c2 : (tensor<8x8xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_hi = stablehlo.dynamic_update_slice %d_lo, %u_hi, %c5, %c2 : (tensor<8x8xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d_hi : tensor<8x8xf32>
}

// ISO-LABEL: func.func @union_cover_middle_hole_then_ends(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %{{.+}}: tensor<4x2xf32>, %[[UMID:.+]]: tensor<2x2xf32>, %[[ULO:.+]]: tensor<1x2xf32>, %[[UHI:.+]]: tensor<1x2xf32>)
// ISO:         %[[DMID:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[UMID]]
// ISO:         %[[DLO:.+]] = stablehlo.dynamic_update_slice %[[DMID]], %[[ULO]]
// ISO:         %[[DHI:.+]] = stablehlo.dynamic_update_slice %[[DLO]], %[[UHI]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[DHI]]

// Multi-dimensional union cover: a 4x4 write covered by four 2x2 quadrants.
func.func @union_cover_2d_quadrants(
    %base: tensor<8x8xf32>, %u_all: tensor<4x4xf32>, %q00: tensor<2x2xf32>,
    %q01: tensor<2x2xf32>, %q10: tensor<2x2xf32>, %q11: tensor<2x2xf32>)
    -> tensor<8x8xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d0 = stablehlo.dynamic_update_slice %base, %u_all, %c1, %c1 : (tensor<8x8xf32>, tensor<4x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d1 = stablehlo.dynamic_update_slice %d0, %q00, %c1, %c1 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %q01, %c1, %c3 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %q10, %c3, %c1 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %q11, %c3, %c3 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d4 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @union_cover_2d_quadrants(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %{{.+}}: tensor<4x4xf32>, %[[Q00:.+]]: tensor<2x2xf32>, %[[Q01:.+]]: tensor<2x2xf32>, %[[Q10:.+]]: tensor<2x2xf32>, %[[Q11:.+]]: tensor<2x2xf32>)
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[Q00]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[Q01]]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[Q10]]
// ISO:         %[[D4:.+]] = stablehlo.dynamic_update_slice %[[D3]], %[[Q11]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D4]]

// Dead DUS partially covered by UpdateWithoutCornersOp whose residual corner is
// then overwritten by a downstream DUS.
func.func @dead_dus_uwc_plus_corner_overwrite(
    %base: tensor<8x8xf32>, %u_block: tensor<3x3xf32>, %u_full: tensor<8x8xf32>,
    %u_corner: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u_block, %c0, %c0 : (tensor<8x8xf32>, tensor<3x3xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %uwc = "enzymexla.update_without_corners"(%d1, %u_full) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %uwc, %u_corner, %c0, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @dead_dus_uwc_plus_corner_overwrite(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %{{.+}}: tensor<3x3xf32>, %[[UFULL:.+]]: tensor<8x8xf32>, %[[UC:.+]]: tensor<2x2xf32>)
// ISO:         %[[UWC:.+]] = "enzymexla.update_without_corners"(%[[BASE]], %[[UFULL]])
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[UWC]], %[[UC]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: partial overlap across two dimensions must keep both writes.
func.func @negative_partial_overlap(
    %base: tensor<8x8xf32>, %u1: tensor<3x3xf32>, %u2: tensor<3x3xf32>) -> tensor<8x8xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c1, %c1 : (tensor<8x8xf32>, tensor<3x3xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<3x3xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_partial_overlap(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<3x3xf32>, %[[U2:.+]]: tensor<3x3xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: middle-hole overwrite plus low end still leaves row 5 live.
func.func @negative_middle_hole_partial_cover(
    %base: tensor<8x8xf32>, %u1: tensor<4x2xf32>, %u_mid: tensor<2x2xf32>, %u_lo: tensor<1x2xf32>)
    -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_mid = stablehlo.dynamic_update_slice %d1, %u_mid, %c3, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d_lo = stablehlo.dynamic_update_slice %d_mid, %u_lo, %c2, %c2 : (tensor<8x8xf32>, tensor<1x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d_lo : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_middle_hole_partial_cover(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<4x2xf32>, %[[UMID:.+]]: tensor<2x2xf32>, %[[ULO:.+]]: tensor<1x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[DMID:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[UMID]]
// ISO:         %[[DLO:.+]] = stablehlo.dynamic_update_slice %[[DMID]], %[[ULO]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[DLO]]

// Negative: candidate dead DUS with a dynamic start offset must be kept.
func.func @negative_dynamic_offset_candidate(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %idx: tensor<i32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %idx, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c0, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_dynamic_offset_candidate(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[IDX:.+]]: tensor<i32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]], %[[IDX]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: intermediate slice overlaps inner DUS corner, so inner DUS is live.
func.func @negative_intermediate_corner_read(
    %base: tensor<8x8xf32>, %u1: tensor<1x4xf32>, %u2: tensor<4x1xf32>, %u3: tensor<1x4xf32>)
    -> (tensor<8x8xf32>, tensor<2x2xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c3 : (tensor<8x8xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c3, %c2 : (tensor<8x8xf32>, tensor<4x1xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %corner = stablehlo.slice %d2 [2:4, 2:4] : (tensor<8x8xf32>) -> tensor<2x2xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %u3, %c2, %c3 : (tensor<8x8xf32>, tensor<1x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d3, %corner : tensor<8x8xf32>, tensor<2x2xf32>
}

// ISO-LABEL: func.func @negative_intermediate_corner_read(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<1x4xf32>, %[[U2:.+]]: tensor<4x1xf32>, %[[U3:.+]]: tensor<1x4xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO:         %[[CORNER:.+]] = stablehlo.slice %[[D2]] [2:4, 2:4]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[D2]], %[[U3]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D3]], %[[CORNER]]

// Negative: inner DUS used as operand 1 ($update) of outer DUS is live.
func.func @negative_dus_used_as_update_operand(
    %outer_base: tensor<8x8xf32>, %inner_base: tensor<4x4xf32>, %u1: tensor<2x2xf32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %inner_base, %u1, %c0, %c0 : (tensor<4x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<4x4xf32>
  %d2 = stablehlo.dynamic_update_slice %outer_base, %d1, %c0, %c0 : (tensor<8x8xf32>, tensor<4x4xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_dus_used_as_update_operand(
// ISO-SAME:    %[[OBASE:.+]]: tensor<8x8xf32>, %[[IBASE:.+]]: tensor<4x4xf32>, %[[U1:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[IBASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[OBASE]], %[[D1]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: inner DUS used as operand 1 ($update) of UpdateWithoutCornersOp is live.
func.func @negative_uwc_used_as_update_operand(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %dst: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c3, %c3 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %uwc = "enzymexla.update_without_corners"(%dst, %d1) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %uwc : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_uwc_used_as_update_operand(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[DST:.+]]: tensor<8x8xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[UWC:.+]] = "enzymexla.update_without_corners"(%[[DST]], %[[D1]])
// ISO:         return %[[UWC]]

// Negative: DUS writes into a corner preserved by UpdateWithoutCornersOp.
func.func @negative_uwc_corner_not_covered(
    %base: tensor<8x8xf32>, %ucorner: tensor<2x2xf32>, %u_full: tensor<8x8xf32>)
    -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %ucorner, %c0, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %uwc = "enzymexla.update_without_corners"(%d1, %u_full) <{dimensionX = 0 : i64, dimensionY = 1 : i64, x1 = 2 : i64, x2 = 6 : i64, y1 = 2 : i64, y2 = 6 : i64}> : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
  return %uwc : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_uwc_corner_not_covered(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[UC:.+]]: tensor<2x2xf32>, %[[UFULL:.+]]: tensor<8x8xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[UC]]
// ISO:         %[[UWC:.+]] = "enzymexla.update_without_corners"(%[[D1]], %[[UFULL]])
// ISO:         return %[[UWC]]

// Negative: unsigned start index 200 : ui8 clamps to 6, disjoint from 0 : ui8.
func.func @negative_unsigned_start_indices_clamped_disjoint(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c200 = stablehlo.constant dense<200> : tensor<ui8>
  %c0 = stablehlo.constant dense<0> : tensor<ui8>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c200, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c0, %c0 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<ui8>, tensor<ui8>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_unsigned_start_indices_clamped_disjoint(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: mismatched sdy.sharding between dead DUS and its operand.
func.func @negative_sdy_sharding_mismatch(
    %base: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
    %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_sdy_sharding_mismatch(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: mismatched mhlo.sharding (both op-to-arg and op-to-op).
func.func @negative_mhlo_sharding_mismatch_op_and_arg(
    %base: tensor<8x8xf32> {mhlo.sharding = "{replicated}"},
    %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %u3: tensor<2x2xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>

  %op_src = stablehlo.add %base, %base {mhlo.sharding = "{replicated}"} : tensor<8x8xf32>
  %d3 = stablehlo.dynamic_update_slice %op_src, %u1, %c2, %c2 {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %u3, %c2, %c2 {mhlo.sharding = "{devices=[2,2]<=[4]}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2, %d4 : tensor<8x8xf32>, tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_mhlo_sharding_mismatch_op_and_arg(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32> {mhlo.sharding = "{replicated}"}, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>, %[[U3:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO:         %[[ADD:.+]] = stablehlo.add %[[BASE]], %[[BASE]]
// ISO:         %[[D3:.+]] = stablehlo.dynamic_update_slice %[[ADD]], %[[U1]]
// ISO:         %[[D4:.+]] = stablehlo.dynamic_update_slice %[[D3]], %[[U3]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]], %[[D4]]

// Negative: multi-result producer carrying mhlo.sharding (tuple sharding) is
// not unpacked and conservatively preserves the dead DUS.
func.func @negative_mhlo_sharding_multi_result_op(
    %init: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>) -> tensor<8x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %w:2 = stablehlo.while(%i = %c0, %s = %init) : tensor<i32>, tensor<8x8xf32>
  attributes {mhlo.sharding = "{{devices=[2,2]<=[4]}, {replicated}}"}
  cond {
    %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next = stablehlo.add %i, %c1 : tensor<i32>
    stablehlo.return %next, %s : tensor<i32>, tensor<8x8xf32>
  }
  %d1 = stablehlo.dynamic_update_slice %w#1, %u1, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 {mhlo.sharding = "{replicated}"} : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d2 : tensor<8x8xf32>
}

// ISO-LABEL: func.func @negative_mhlo_sharding_multi_result_op(
// ISO:         %[[W:.+]]:2 = stablehlo.while
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[W]]#1,
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]],
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D2]]

// Negative: multi-use DUS returned directly alongside covering DUS is live.
func.func @neg_multi_use_prev_dus_no_fork(
    %base: tensor<8x8xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>)
    -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c2 : (tensor<8x8xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<8x8xf32>
  return %d1, %d2 : tensor<8x8xf32>, tensor<8x8xf32>
}

// ISO-LABEL: func.func @neg_multi_use_prev_dus_no_fork(
// ISO-SAME:    %[[BASE:.+]]: tensor<8x8xf32>, %[[U1:.+]]: tensor<2x2xf32>, %[[U2:.+]]: tensor<2x2xf32>
// ISO:         %[[D1:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[D1]], %[[D2]]

// Negative: chain visits exceeding kProvenanceWalkBudget (128) stop
// conservatively. Visit 1 inspects %d0, visits 2..128 inspect %d1..%d127,
// and visit 129 hits the budget on %d128 before reaching %cover.
func.func @negative_dead_check_visit_budget_exceeded(
    %base: tensor<17x8xf32>, %u1: tensor<1x1xf32>, %u2: tensor<1x1xf32>, %other: tensor<1x1xf32>)
    -> tensor<17x8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c3 = stablehlo.constant dense<3> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c5 = stablehlo.constant dense<5> : tensor<i32>
  %c6 = stablehlo.constant dense<6> : tensor<i32>
  %c7 = stablehlo.constant dense<7> : tensor<i32>
  %c8 = stablehlo.constant dense<8> : tensor<i32>
  %c9 = stablehlo.constant dense<9> : tensor<i32>
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c11 = stablehlo.constant dense<11> : tensor<i32>
  %c12 = stablehlo.constant dense<12> : tensor<i32>
  %c13 = stablehlo.constant dense<13> : tensor<i32>
  %c14 = stablehlo.constant dense<14> : tensor<i32>
  %c15 = stablehlo.constant dense<15> : tensor<i32>
  %c16 = stablehlo.constant dense<16> : tensor<i32>
  %d0 = stablehlo.dynamic_update_slice %base, %u1, %c0, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d1 = stablehlo.dynamic_update_slice %d0, %other, %c0, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %other, %c0, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d3 = stablehlo.dynamic_update_slice %d2, %other, %c0, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d4 = stablehlo.dynamic_update_slice %d3, %other, %c0, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d5 = stablehlo.dynamic_update_slice %d4, %other, %c0, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d6 = stablehlo.dynamic_update_slice %d5, %other, %c0, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d7 = stablehlo.dynamic_update_slice %d6, %other, %c0, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d8 = stablehlo.dynamic_update_slice %d7, %other, %c1, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d9 = stablehlo.dynamic_update_slice %d8, %other, %c1, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d10 = stablehlo.dynamic_update_slice %d9, %other, %c1, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d11 = stablehlo.dynamic_update_slice %d10, %other, %c1, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d12 = stablehlo.dynamic_update_slice %d11, %other, %c1, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d13 = stablehlo.dynamic_update_slice %d12, %other, %c1, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d14 = stablehlo.dynamic_update_slice %d13, %other, %c1, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d15 = stablehlo.dynamic_update_slice %d14, %other, %c1, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d16 = stablehlo.dynamic_update_slice %d15, %other, %c2, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d17 = stablehlo.dynamic_update_slice %d16, %other, %c2, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d18 = stablehlo.dynamic_update_slice %d17, %other, %c2, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d19 = stablehlo.dynamic_update_slice %d18, %other, %c2, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d20 = stablehlo.dynamic_update_slice %d19, %other, %c2, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d21 = stablehlo.dynamic_update_slice %d20, %other, %c2, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d22 = stablehlo.dynamic_update_slice %d21, %other, %c2, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d23 = stablehlo.dynamic_update_slice %d22, %other, %c2, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d24 = stablehlo.dynamic_update_slice %d23, %other, %c3, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d25 = stablehlo.dynamic_update_slice %d24, %other, %c3, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d26 = stablehlo.dynamic_update_slice %d25, %other, %c3, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d27 = stablehlo.dynamic_update_slice %d26, %other, %c3, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d28 = stablehlo.dynamic_update_slice %d27, %other, %c3, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d29 = stablehlo.dynamic_update_slice %d28, %other, %c3, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d30 = stablehlo.dynamic_update_slice %d29, %other, %c3, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d31 = stablehlo.dynamic_update_slice %d30, %other, %c3, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d32 = stablehlo.dynamic_update_slice %d31, %other, %c4, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d33 = stablehlo.dynamic_update_slice %d32, %other, %c4, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d34 = stablehlo.dynamic_update_slice %d33, %other, %c4, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d35 = stablehlo.dynamic_update_slice %d34, %other, %c4, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d36 = stablehlo.dynamic_update_slice %d35, %other, %c4, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d37 = stablehlo.dynamic_update_slice %d36, %other, %c4, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d38 = stablehlo.dynamic_update_slice %d37, %other, %c4, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d39 = stablehlo.dynamic_update_slice %d38, %other, %c4, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d40 = stablehlo.dynamic_update_slice %d39, %other, %c5, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d41 = stablehlo.dynamic_update_slice %d40, %other, %c5, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d42 = stablehlo.dynamic_update_slice %d41, %other, %c5, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d43 = stablehlo.dynamic_update_slice %d42, %other, %c5, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d44 = stablehlo.dynamic_update_slice %d43, %other, %c5, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d45 = stablehlo.dynamic_update_slice %d44, %other, %c5, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d46 = stablehlo.dynamic_update_slice %d45, %other, %c5, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d47 = stablehlo.dynamic_update_slice %d46, %other, %c5, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d48 = stablehlo.dynamic_update_slice %d47, %other, %c6, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d49 = stablehlo.dynamic_update_slice %d48, %other, %c6, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d50 = stablehlo.dynamic_update_slice %d49, %other, %c6, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d51 = stablehlo.dynamic_update_slice %d50, %other, %c6, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d52 = stablehlo.dynamic_update_slice %d51, %other, %c6, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d53 = stablehlo.dynamic_update_slice %d52, %other, %c6, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d54 = stablehlo.dynamic_update_slice %d53, %other, %c6, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d55 = stablehlo.dynamic_update_slice %d54, %other, %c6, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d56 = stablehlo.dynamic_update_slice %d55, %other, %c7, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d57 = stablehlo.dynamic_update_slice %d56, %other, %c7, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d58 = stablehlo.dynamic_update_slice %d57, %other, %c7, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d59 = stablehlo.dynamic_update_slice %d58, %other, %c7, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d60 = stablehlo.dynamic_update_slice %d59, %other, %c7, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d61 = stablehlo.dynamic_update_slice %d60, %other, %c7, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d62 = stablehlo.dynamic_update_slice %d61, %other, %c7, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d63 = stablehlo.dynamic_update_slice %d62, %other, %c7, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d64 = stablehlo.dynamic_update_slice %d63, %other, %c8, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d65 = stablehlo.dynamic_update_slice %d64, %other, %c8, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d66 = stablehlo.dynamic_update_slice %d65, %other, %c8, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d67 = stablehlo.dynamic_update_slice %d66, %other, %c8, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d68 = stablehlo.dynamic_update_slice %d67, %other, %c8, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d69 = stablehlo.dynamic_update_slice %d68, %other, %c8, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d70 = stablehlo.dynamic_update_slice %d69, %other, %c8, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d71 = stablehlo.dynamic_update_slice %d70, %other, %c8, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d72 = stablehlo.dynamic_update_slice %d71, %other, %c9, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d73 = stablehlo.dynamic_update_slice %d72, %other, %c9, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d74 = stablehlo.dynamic_update_slice %d73, %other, %c9, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d75 = stablehlo.dynamic_update_slice %d74, %other, %c9, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d76 = stablehlo.dynamic_update_slice %d75, %other, %c9, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d77 = stablehlo.dynamic_update_slice %d76, %other, %c9, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d78 = stablehlo.dynamic_update_slice %d77, %other, %c9, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d79 = stablehlo.dynamic_update_slice %d78, %other, %c9, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d80 = stablehlo.dynamic_update_slice %d79, %other, %c10, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d81 = stablehlo.dynamic_update_slice %d80, %other, %c10, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d82 = stablehlo.dynamic_update_slice %d81, %other, %c10, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d83 = stablehlo.dynamic_update_slice %d82, %other, %c10, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d84 = stablehlo.dynamic_update_slice %d83, %other, %c10, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d85 = stablehlo.dynamic_update_slice %d84, %other, %c10, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d86 = stablehlo.dynamic_update_slice %d85, %other, %c10, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d87 = stablehlo.dynamic_update_slice %d86, %other, %c10, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d88 = stablehlo.dynamic_update_slice %d87, %other, %c11, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d89 = stablehlo.dynamic_update_slice %d88, %other, %c11, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d90 = stablehlo.dynamic_update_slice %d89, %other, %c11, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d91 = stablehlo.dynamic_update_slice %d90, %other, %c11, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d92 = stablehlo.dynamic_update_slice %d91, %other, %c11, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d93 = stablehlo.dynamic_update_slice %d92, %other, %c11, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d94 = stablehlo.dynamic_update_slice %d93, %other, %c11, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d95 = stablehlo.dynamic_update_slice %d94, %other, %c11, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d96 = stablehlo.dynamic_update_slice %d95, %other, %c12, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d97 = stablehlo.dynamic_update_slice %d96, %other, %c12, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d98 = stablehlo.dynamic_update_slice %d97, %other, %c12, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d99 = stablehlo.dynamic_update_slice %d98, %other, %c12, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d100 = stablehlo.dynamic_update_slice %d99, %other, %c12, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d101 = stablehlo.dynamic_update_slice %d100, %other, %c12, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d102 = stablehlo.dynamic_update_slice %d101, %other, %c12, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d103 = stablehlo.dynamic_update_slice %d102, %other, %c12, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d104 = stablehlo.dynamic_update_slice %d103, %other, %c13, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d105 = stablehlo.dynamic_update_slice %d104, %other, %c13, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d106 = stablehlo.dynamic_update_slice %d105, %other, %c13, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d107 = stablehlo.dynamic_update_slice %d106, %other, %c13, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d108 = stablehlo.dynamic_update_slice %d107, %other, %c13, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d109 = stablehlo.dynamic_update_slice %d108, %other, %c13, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d110 = stablehlo.dynamic_update_slice %d109, %other, %c13, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d111 = stablehlo.dynamic_update_slice %d110, %other, %c13, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d112 = stablehlo.dynamic_update_slice %d111, %other, %c14, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d113 = stablehlo.dynamic_update_slice %d112, %other, %c14, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d114 = stablehlo.dynamic_update_slice %d113, %other, %c14, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d115 = stablehlo.dynamic_update_slice %d114, %other, %c14, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d116 = stablehlo.dynamic_update_slice %d115, %other, %c14, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d117 = stablehlo.dynamic_update_slice %d116, %other, %c14, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d118 = stablehlo.dynamic_update_slice %d117, %other, %c14, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d119 = stablehlo.dynamic_update_slice %d118, %other, %c14, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d120 = stablehlo.dynamic_update_slice %d119, %other, %c15, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d121 = stablehlo.dynamic_update_slice %d120, %other, %c15, %c1 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d122 = stablehlo.dynamic_update_slice %d121, %other, %c15, %c2 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d123 = stablehlo.dynamic_update_slice %d122, %other, %c15, %c3 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d124 = stablehlo.dynamic_update_slice %d123, %other, %c15, %c4 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d125 = stablehlo.dynamic_update_slice %d124, %other, %c15, %c5 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d126 = stablehlo.dynamic_update_slice %d125, %other, %c15, %c6 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d127 = stablehlo.dynamic_update_slice %d126, %other, %c15, %c7 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %d128 = stablehlo.dynamic_update_slice %d127, %other, %c16, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  %cover = stablehlo.dynamic_update_slice %d128, %u2, %c0, %c0 : (tensor<17x8xf32>, tensor<1x1xf32>, tensor<i32>, tensor<i32>) -> tensor<17x8xf32>
  return %cover : tensor<17x8xf32>
}

// ISO-LABEL: func.func @negative_dead_check_visit_budget_exceeded(
// ISO-SAME:    %[[BASE:.+]]: tensor<17x8xf32>, %[[U1:.+]]: tensor<1x1xf32>, %[[U2:.+]]: tensor<1x1xf32>, %[[OTHER:.+]]: tensor<1x1xf32>
// ISO:         %[[D0:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[U1]]
// ISO:         stablehlo.dynamic_update_slice %[[D0]], %[[OTHER]]
// ISO-COUNT-127: stablehlo.dynamic_update_slice %{{.+}}, %[[OTHER]]
// ISO:         %[[COVER:.+]] = stablehlo.dynamic_update_slice %{{.+}}, %[[U2]]
// ISO-NOT:     stablehlo.dynamic_update_slice
// ISO:         return %[[COVER]]
