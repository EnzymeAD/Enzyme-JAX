// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_op_canon<16>;merge_consecutive_reshapes<16>;broadcast_in_dim_op_canon<16>;broadcast_in_dim_simplify<16>(64);cse_reshape<16>;reshape_broadcast<1>;broadcast_reshape<1>;reshape_gather;reshape_elementwise(1)},transform-interpreter,enzyme-hlo-remove-transform,sdy-propagation-pipeline,sdy-close-shardings)" | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=reshape_op_canon<16>;merge_consecutive_reshapes<16>;broadcast_in_dim_op_canon<16>;broadcast_in_dim_simplify<16>(64);cse_reshape<16>;reshape_broadcast<1>;broadcast_reshape<1>;elementwise_reshape_like;reshape_elementwise_only_fusible(1)},transform-interpreter,enzyme-hlo-remove-transform)" | FileCheck %s --check-prefix=DOWN

sdy.mesh @mesh = <["x"=2, "y"=2]>

// A 2D (gridDim=3, blockDim=2) subgraph shared across multiple stages and
// exiting through broadcast_in_dim + reshape collapses completely to 6x4 so
// Shardy preserves [{"x"}, {"y"}] sharding without replicating the 3-sized dim.
// CHECK-LABEL: func.func @block_reshape_sharding(
// CHECK-NOT: tensor<3x2x4
// CHECK-NOT: tensor<5x3x2x4
// CHECK-NOT: sdy.reshard
// CHECK-NOT: sdy.all_gather
// CHECK: "stablehlo.gather"({{.+}}) <{{.+}}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<8xf32>, tensor<6x4x1xi64>) -> tensor<6x4xf32>
// CHECK: stablehlo.exponential_minus_one {{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<6x4xf32>
// DOWN-LABEL: func.func @block_reshape_sharding(
// DOWN: return
func.func @block_reshape_sharding(
    %table: tensor<8xf32>,
    %idx: tensor<6x4xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
    %a: tensor<1x6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>},
    %b: tensor<1x6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>},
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

  // Stage 1 and Stage 2 both reuse %shared.
  %a_blk = stablehlo.reshape %a : (tensor<1x6x4xf32>) -> tensor<3x2x4xf32>
  %b_blk = stablehlo.reshape %b : (tensor<1x6x4xf32>) -> tensor<3x2x4xf32>
  %s1 = stablehlo.multiply %a_blk, %shared : tensor<3x2x4xf32>
  %s2 = stablehlo.multiply %b_blk, %shared : tensor<3x2x4xf32>

  %s1_b = stablehlo.broadcast_in_dim %s1, dims = [1, 2, 3] : (tensor<3x2x4xf32>) -> tensor<5x3x2x4xf32>
  %s1_out = stablehlo.reshape %s1_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>
  %s2_b = stablehlo.broadcast_in_dim %s2, dims = [1, 2, 3] : (tensor<3x2x4xf32>) -> tensor<5x3x2x4xf32>
  %s2_out = stablehlo.reshape %s2_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>

  // Float invariant dim + transposed bool constant broadcasts.
  %cf_b = stablehlo.broadcast_in_dim %cf, dims = [0, 1] : (tensor<5x3xf32>) -> tensor<5x3x2x4xf32>
  %cf_out = stablehlo.reshape %cf_b : (tensor<5x3x2x4xf32>) -> tensor<5x6x4xf32>
  %cm_b = stablehlo.broadcast_in_dim %cmask, dims = [2, 1] : (tensor<2x3xi1>) -> tensor<5x3x2x4xi1>
  %cm_out = stablehlo.reshape %cm_b : (tensor<5x3x2x4xi1>) -> tensor<5x6x4xi1>

  // Sibling reshapes with distinct target shapes on an elementwise result.
  %ab_sum = stablehlo.add %a_blk, %b_blk : tensor<3x2x4xf32>
  %ab_2d = stablehlo.reshape %ab_sum : (tensor<3x2x4xf32>) -> tensor<6x4xf32>
  %ab_3d = stablehlo.reshape %ab_sum : (tensor<3x2x4xf32>) -> tensor<1x6x4xf32>

  return %s1_out, %s2_out, %cf_out, %cm_out, %ab_2d, %ab_3d :
      tensor<5x6x4xf32>, tensor<5x6x4xf32>, tensor<5x6x4xf32>,
      tensor<5x6x4xi1>, tensor<6x4xf32>, tensor<1x6x4xf32>
}
