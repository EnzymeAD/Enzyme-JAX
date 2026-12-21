// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_op_canon<16>;merge_consecutive_reshapes<16>;broadcast_in_dim_op_canon<16>;broadcast_in_dim_simplify<16>(64);cse_reshape<16>;reshape_broadcast<1>;broadcast_reshape<1>;reshape_gather;reshape_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform)" | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_op_canon<16>;merge_consecutive_reshapes<16>;broadcast_in_dim_op_canon<16>;broadcast_in_dim_simplify<16>(64);cse_reshape<16>;reshape_broadcast<1>;broadcast_reshape<1>;reshape_gather;reshape_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform)" | stablehlo-translate --interpret --allow-unregistered-dialect

// Semantic verification via stablehlo-translate --interpret for
// ReshapeBroadcast operand regrouping, BroadcastInDimSimplify float invariant
// dim dropping and constant broadcast dim sorting, and ReshapeElementwise
// sibling reshape redirection.

// CHECK-LABEL: func.func @block_collapse(
// CHECK-NOT: tensor<3x2x4
// CHECK-NOT: tensor<5x3x2x4
func.func @block_collapse(
    %table: tensor<8xf32>,
    %idx: tensor<6x4xi64>,
    %a: tensor<1x6x4xf32>,
    %b: tensor<1x6x4xf32>,
    %scale: tensor<1xf32>)
    -> (tensor<5x6x4xf32>, tensor<5x6x4xf32>, tensor<5x6x4xf32>, tensor<5x6x4xi1>, tensor<6x4xf32>, tensor<1x6x4xf32>) {
  %c1 = stablehlo.constant dense<1> : tensor<3x2x4x1xi64>
  %cf = stablehlo.constant dense<[[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0], [4.0, 4.0, 4.0], [5.0, 5.0, 5.0]]> : tensor<5x3xf32>
  %cmask = stablehlo.constant dense<[[true, false, true], [false, true, false]]> : tensor<2x3xi1>

  %idx_blk = stablehlo.reshape %idx : (tensor<6x4xi64>) -> tensor<3x2x4x1xi64>
  %idx_off = stablehlo.add %idx_blk, %c1 : tensor<3x2x4x1xi64>
  %g = "stablehlo.gather"(%table, %idx_off) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      start_index_map = [0],
      index_vector_dim = 3
    >,
    indices_are_sorted = false,
    slice_sizes = array<i64: 1>
  }> : (tensor<8xf32>, tensor<3x2x4x1xi64>) -> tensor<3x2x4xf32>

  %sb = stablehlo.broadcast_in_dim %scale, dims = [0] : (tensor<1xf32>) -> tensor<3x2x4xf32>
  %diff = stablehlo.subtract %sb, %g : tensor<3x2x4xf32>
  %shared = stablehlo.exponential_minus_one %diff : tensor<3x2x4xf32>

  %a_blk = stablehlo.reshape %a : (tensor<1x6x4xf32>) -> tensor<3x2x4xf32>
  %b_blk = stablehlo.reshape %b : (tensor<1x6x4xf32>) -> tensor<3x2x4xf32>
  %s1 = stablehlo.multiply %a_blk, %shared : tensor<3x2x4xf32>
  %s2 = stablehlo.multiply %b_blk, %shared : tensor<3x2x4xf32>

  %s1_b = stablehlo.broadcast_in_dim %s1, dims = [1, 2, 3] : (tensor<3x2x4xf32>) -> tensor<5x3x2x4xf32>
  %s1_out = stablehlo.reshape %s1_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>
  %s2_b = stablehlo.broadcast_in_dim %s2, dims = [1, 2, 3] : (tensor<3x2x4xf32>) -> tensor<5x3x2x4xf32>
  %s2_out = stablehlo.reshape %s2_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>

  %cf_b = stablehlo.broadcast_in_dim %cf, dims = [0, 1] : (tensor<5x3xf32>) -> tensor<5x3x2x4xf32>
  %cf_out = stablehlo.reshape %cf_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>
  %cm_b = stablehlo.broadcast_in_dim %cmask, dims = [2, 1] : (tensor<2x3xi1>) -> tensor<5x3x2x4xi1>
  %cm_out = stablehlo.reshape %cm_b : (tensor<5x3x2x4xi1>) -> tensor<5x6x4xi1>

  %ab_sum = stablehlo.add %a_blk, %b_blk : tensor<3x2x4xf32>
  %ab_2d = stablehlo.reshape %ab_sum : (tensor<3x2x4xf32>) -> tensor<6x4xf32>
  %ab_3d = stablehlo.reshape %ab_sum : (tensor<3x2x4xf32>) -> tensor<1x6x4xf32>

  return %s1_out, %s2_out, %cf_out, %cm_out, %ab_2d, %ab_3d :
      tensor<5x6x4xf32>, tensor<5x6x4xf32>, tensor<5x6x4xf32>,
      tensor<5x6x4xi1>, tensor<6x4xf32>, tensor<1x6x4xf32>
}

// CHECK-LABEL: func.func @permuted_and_split(
// CHECK-SAME: %[[X:.+]]: tensor<2x3x2xi32>, %[[Y:.+]]: tensor<6x2xi32>)
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reshape %[[X]] : (tensor<2x3x2xi32>) -> tensor<2x6xi32>
// CHECK-NEXT: %[[B1:.+]] = stablehlo.broadcast_in_dim %[[R1]], dims = [2, 1] : (tensor<2x6xi32>) -> tensor<2x6x2xi32>
// CHECK-NEXT: %[[R2:.+]] = stablehlo.reshape %[[Y]] : (tensor<6x2xi32>) -> tensor<3x2x2xi32>
// CHECK-NEXT: %[[B2:.+]] = stablehlo.broadcast_in_dim %[[R2]], dims = [1, 2, 3] : (tensor<3x2x2xi32>) -> tensor<2x3x2x2xi32>
// CHECK-NEXT: return %[[B1]], %[[B2]]
func.func @permuted_and_split(%x: tensor<2x3x2xi32>, %y: tensor<6x2xi32>) -> (tensor<2x6x2xi32>, tensor<2x3x2x2xi32>) {
  %b1 = stablehlo.broadcast_in_dim %x, dims = [3, 1, 2] : (tensor<2x3x2xi32>) -> tensor<2x3x2x2xi32>
  %r1 = stablehlo.reshape %b1 : (tensor<2x3x2x2xi32>) -> tensor<2x6x2xi32>
  %b2 = stablehlo.broadcast_in_dim %y, dims = [1, 2] : (tensor<6x2xi32>) -> tensor<2x6x2xi32>
  %r2 = stablehlo.reshape %b2 : (tensor<2x6x2xi32>) -> tensor<2x3x2x2xi32>
  return %r1, %r2 : tensor<2x6x2xi32>, tensor<2x3x2x2xi32>
}

func.func @main() {
  %table = stablehlo.constant dense<[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]> : tensor<8xf32>
  %idx = stablehlo.constant dense<[
    [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5],
    [3, 4, 5, 6], [0, 2, 4, 6], [1, 3, 5, 0]
  ]> : tensor<6x4xi64>
  %a = stablehlo.constant dense<2.0> : tensor<1x6x4xf32>
  %b = stablehlo.constant dense<3.0> : tensor<1x6x4xf32>
  %scale = stablehlo.constant dense<[1.0]> : tensor<1xf32>

  %r0, %r1, %r2, %r3, %r4, %r5 = func.call @block_collapse(
      %table, %idx, %a, %b, %scale)
      : (tensor<8xf32>, tensor<6x4xi64>, tensor<1x6x4xf32>, tensor<1x6x4xf32>, tensor<1xf32>)
      -> (tensor<5x6x4xf32>, tensor<5x6x4xf32>, tensor<5x6x4xf32>,
          tensor<5x6x4xi1>, tensor<6x4xf32>, tensor<1x6x4xf32>)

  %r0_s = stablehlo.slice %r0 [0:1, 0:1, 0:4] : (tensor<5x6x4xf32>) -> tensor<1x1x4xf32>
  check.expect_almost_eq_const %r0_s, dense<[[[1.29744256, 0.0, -0.78693867, -1.2642411]]]> : tensor<1x1x4xf32>
  %r1_s = stablehlo.slice %r1 [4:5, 0:1, 0:4] : (tensor<5x6x4xf32>) -> tensor<1x1x4xf32>
  check.expect_almost_eq_const %r1_s, dense<[[[1.94616377, 0.0, -1.180408, -1.89636171]]]> : tensor<1x1x4xf32>

  %r2_s = stablehlo.slice %r2 [0:5, 5:6, 3:4] : (tensor<5x6x4xf32>) -> tensor<5x1x1xf32>
  check.expect_eq_const %r2_s, dense<[[[1.0]], [[2.0]], [[3.0]], [[4.0]], [[5.0]]]> : tensor<5x1x1xf32>

  %r3_s = stablehlo.slice %r3 [0:1, 0:6, 0:1] : (tensor<5x6x4xi1>) -> tensor<1x6x1xi1>
  check.expect_eq_const %r3_s, dense<[[[true], [false], [false], [true], [true], [false]]]> : tensor<1x6x1xi1>

  check.expect_eq_const %r4, dense<5.0> : tensor<6x4xf32>
  check.expect_eq_const %r5, dense<5.0> : tensor<1x6x4xf32>

  %px = stablehlo.constant dense<[[[0, 1], [2, 3], [4, 5]], [[10, 11], [12, 13], [14, 15]]]> : tensor<2x3x2xi32>
  %py = stablehlo.constant dense<[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]]> : tensor<6x2xi32>
  %p1, %p2 = func.call @permuted_and_split(%px, %py) : (tensor<2x3x2xi32>, tensor<6x2xi32>) -> (tensor<2x6x2xi32>, tensor<2x3x2x2xi32>)
  %p1_s = stablehlo.slice %p1 [0:1, 0:6, 0:2] : (tensor<2x6x2xi32>) -> tensor<1x6x2xi32>
  check.expect_eq_const %p1_s, dense<[[[0, 10], [1, 11], [2, 12], [3, 13], [4, 14], [5, 15]]]> : tensor<1x6x2xi32>
  %p2_s = stablehlo.slice %p2 [1:2, 0:3, 0:2, 0:2] : (tensor<2x3x2x2xi32>) -> tensor<1x3x2x2xi32>
  check.expect_eq_const %p2_s, dense<[[[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[8, 9], [10, 11]]]]> : tensor<1x3x2x2xi32>
  return
}
