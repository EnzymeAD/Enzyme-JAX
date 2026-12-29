// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_index_runs_to_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The rewrite of a gather into the runs of its constant indices carries the
// gather's sdy.sharding over to the result. Where the gather reads its whole
// operand in order, the result is the operand itself, which replaces the
// gather only if it already carries that sharding.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @runs_keep_sharding(
    %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<6xf32> {
  %idx = stablehlo.constant dense<[[3], [4], [5], [0], [1], [2]]> : tensor<6x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// CHECK-LABEL: func.func @runs_keep_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}

func.func @whole_operand_same_sharding(
    %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<6xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [3], [4], [5]]> : tensor<6x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// CHECK-LABEL: func.func @whole_operand_same_sharding(
// CHECK-SAME: %[[X:.+]]: tensor<6xf32>
// CHECK-NOT: stablehlo.gather
// CHECK: return %[[X]]

func.func @whole_operand_other_sharding(
    %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<6xf32> {
  %idx = stablehlo.constant dense<[[0], [1], [2], [3], [4], [5]]> : tensor<6x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<6xf32>, tensor<6x1xi64>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}

// CHECK-LABEL: func.func @whole_operand_other_sharding
// CHECK: stablehlo.gather
// CHECK-SAME: {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>}

func.func @nested_runs_keep_sharding(
    %arg0: tensor<3x4x5xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) -> tensor<4x5xf32> {
  %idx = stablehlo.constant dense<[[[1, 0, 1], [1, 0, 2], [1, 0, 3], [1, 0, 4], [1, 1, 0]],
                                   [[1, 1, 1], [1, 1, 2], [1, 1, 3], [1, 1, 4], [1, 2, 0]],
                                   [[1, 2, 1], [1, 2, 2], [1, 2, 3], [1, 2, 4], [1, 3, 0]],
                                   [[1, 3, 1], [1, 3, 2], [1, 3, 3], [1, 3, 4], [2, 0, 0]]]> : tensor<4x5x3xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      index_vector_dim = 2,
      start_index_map = [0, 1, 2]
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3x4x5xf32>, tensor<4x5x3xi64>) -> tensor<4x5xf32>
  return %0 : tensor<4x5xf32>
}

// CHECK-LABEL: func.func @nested_runs_keep_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.concatenate {{.*}}, dim = 0 : (tensor<3x1xf32>, tensor<1x1xf32>) -> tensor<4x1xf32>
// CHECK-NEXT: stablehlo.concatenate {{.*}}, dim = 1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4x4xf32>, tensor<4x1xf32>) -> tensor<4x5xf32>
