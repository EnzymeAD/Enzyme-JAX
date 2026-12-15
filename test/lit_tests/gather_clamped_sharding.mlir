// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-opt{max_constant_expansion=1})" %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=gather_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=CANON

sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @gather_clamped_preserves_sharding(
    %arg0: tensor<6x4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> tensor<6x4x4xf32> {
  %k = stablehlo.iota dim = 0 : tensor<6x4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<6x4x4x1xi64>
  %i = stablehlo.iota dim = 2 : tensor<6x4x4x1xi64>
  %c1 = stablehlo.constant dense<1> : tensor<6x4x4x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<6x4x4x1xi64>
  %km1 = stablehlo.subtract %k, %c1 : tensor<6x4x4x1xi64>
  %k_clamped = stablehlo.maximum %km1, %c0 : tensor<6x4x4x1xi64>
  %idx = stablehlo.concatenate %k_clamped, %j, %i, dim = 3 : (tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>, tensor<6x4x4x1xi64>) -> tensor<6x4x4x3xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1, 2],
      index_vector_dim = 3,
      start_index_map = [0, 1, 2]
    >,
    slice_sizes = array<i64: 1, 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<6x4x4xf32>, tensor<6x4x4x3xi64>) -> tensor<6x4x4xf32>
  return %0 : tensor<6x4x4xf32>
}

// CHECK-LABEL: func.func @gather_clamped_preserves_sharding
// CHECK-NOT:     stablehlo.gather
// CHECK:         stablehlo.concatenate {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}

// A no-op clamp folds the view to the operand itself, which only stands in for
// the gather when it already carries the gather's sharding. The index tensors
// exceed the 4096 elements the evaluating iota matcher handles, so that these
// gathers reach the clamped rewrite.
func.func @gather_folded_same_sharding(
    %arg0: tensor<5000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<5000xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5000x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5000x1xi64>
  %idx = stablehlo.maximum %k, %c0 : tensor<5000x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<5000xf32>, tensor<5000x1xi64>) -> tensor<5000xf32>
  return %0 : tensor<5000xf32>
}

// CANON-LABEL: func.func @gather_folded_same_sharding
// CANON-NOT:     stablehlo.gather
// CANON:         return %arg0

func.func @gather_folded_other_sharding(
    %arg0: tensor<5000xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<5000xf32> {
  %k = stablehlo.iota dim = 0 : tensor<5000x1xi64>
  %c0 = stablehlo.constant dense<0> : tensor<5000x1xi64>
  %idx = stablehlo.maximum %k, %c0 : tensor<5000x1xi64>
  %0 = "stablehlo.gather"(%arg0, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>} : (tensor<5000xf32>, tensor<5000x1xi64>) -> tensor<5000xf32>
  return %0 : tensor<5000xf32>
}

// CANON-LABEL: func.func @gather_folded_other_sharding
// CANON:         stablehlo.gather
// CANON-SAME:    {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}]>]>}
