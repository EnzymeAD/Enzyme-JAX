// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_table_to_select" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// Result-shaped ops emitted for a replicated table lookup carry the gather's
// sdy.sharding; a sharded table is left alone.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @lookup_keeps_sharding(
    %table: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>}) -> tensor<4x6xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @lookup_keeps_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.reshape %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4x6x1xi64>) -> tensor<4x6xi64>
// CHECK: sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} dense<0>
// CHECK: stablehlo.compare LE, {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: stablehlo.broadcast_in_dim {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} dense<1>
// CHECK: stablehlo.compare LE, {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: stablehlo.broadcast_in_dim {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: stablehlo.broadcast_in_dim {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: stablehlo.select {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: %[[SEL:.+]] = stablehlo.select {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x6xi1>, tensor<4x6xf32>
// CHECK-NEXT: return %[[SEL]]

func.func @sharded_table_kept(
    %table: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %idx: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>}) -> tensor<4x6xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @sharded_table_kept
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// An unreduced table or unreduced gather result is left alone so pivot
// constants and comparisons are not tagged with unreduced axes.
func.func @unreduced_table_kept(
    %a: tensor<3x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
    %b: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %idx: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}, {}]>}) -> tensor<4x6xf32> {
  %table = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] {
    sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}], unreduced={"x"}>]>
  } : (tensor<3x4xf32>, tensor<4xf32>) -> tensor<3xf32>
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {}]>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @unreduced_table_kept
// CHECK: "stablehlo.gather"

func.func @unreduced_result_kept(
    %table: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}, {}]>}) -> tensor<4x6xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}], unreduced={"y"}>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @unreduced_result_kept
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// When the indices already have the result shape with a different closed
// sharding, reshard them once before the tree instead of letting each compare
// emit its own collective.
func.func @mismatched_index_sharding(
    %table: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x6xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<4x6xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<4xf32>, tensor<4x6xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @mismatched_index_sharding
// CHECK-SAME: %[[TABLE:.+]]: tensor<4xf32>
// CHECK-SAME: %[[IDX:.+]]: tensor<4x6xi64>
// CHECK-NOT: stablehlo.gather
// CHECK: %[[RESHARD:.+]] = sdy.reshard %[[IDX]] <@mesh, [{"x"}, {"y"}]> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %[[RESHARD]],
// CHECK: stablehlo.compare LE, %[[RESHARD]],
// CHECK: stablehlo.compare LE, %[[RESHARD]],
// CHECK-NOT: sdy.reshard
// CHECK: return

// Open index shardings are not frozen with an sdy.reshard so propagation can
// still align them without communication.
func.func @open_index_sharding_no_reshard(
    %table: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x6xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x", ?}, {?}]>}) -> tensor<4x6xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3xf32>, tensor<4x6xi64>) -> tensor<4x6xf32>
  return %g : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @open_index_sharding_no_reshard
// CHECK-SAME: %[[TABLE:.+]]: tensor<3xf32>
// CHECK-SAME: %[[IDX:.+]]: tensor<4x6xi64>
// CHECK-NOT: stablehlo.gather
// CHECK-NOT: sdy.reshard
// CHECK: stablehlo.compare LE, %[[IDX]],
// CHECK: return

// Sharded pivots use sdy.constant so MLIR's constant folder does not merge
// equal pivot values across lookups with different shardings or with a
// pre-existing differently-sharded stablehlo.constant.
func.func @two_lookups_different_shardings(
    %table: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx1: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
    %idx2: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>}) -> (tensor<4x6xf32>, tensor<4x6xf32>) {
  %g1 = "stablehlo.gather"(%table, %idx1) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  %g2 = "stablehlo.gather"(%table, %idx2) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g1, %g2 : tensor<4x6xf32>, tensor<4x6xf32>
}

// CHECK-LABEL: func.func @two_lookups_different_shardings
// CHECK-NOT: stablehlo.gather
// CHECK: %[[XY0:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} dense<0> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %{{.+}}, %[[XY0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: %[[XY1:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} dense<1> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %{{.+}}, %[[XY1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: %[[YX0:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} dense<0> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %{{.+}}, %[[YX0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK: %[[YX1:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} dense<1> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %{{.+}}, %[[YX1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK: return

func.func @existing_constant_different_sharding(
    %table: tensor<3xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>},
    %idx: tensor<4x6x1xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>}) -> (tensor<4x6xf32>, tensor<4x6xi64>) {
  %other = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} dense<0> : tensor<4x6xi64>
  %g = "stablehlo.gather"(%table, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 2,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<3xf32>, tensor<4x6x1xi64>) -> tensor<4x6xf32>
  return %g, %other : tensor<4x6xf32>, tensor<4x6xi64>
}

// CHECK-LABEL: func.func @existing_constant_different_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: %[[OTHER:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} dense<0> : tensor<4x6xi64>
// CHECK: %[[P0:.+]] = sdy.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} dense<0> : tensor<4x6xi64>
// CHECK: stablehlo.compare LE, %{{.+}}, %[[P0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK: return %{{.+}}, %[[OTHER]]
