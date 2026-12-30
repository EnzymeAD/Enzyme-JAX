// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_index_runs_to_dynamic_update_slices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=scatter_index_runs_to_dynamic_update_slices;dus_to_i32" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The rewrite of a scatter into the runs of its constant indices carries the
// scatter's shardings over to the dynamic_update_slice of each run, whose
// starts are in the form that dus_to_i32 leaves alone.
sdy.mesh @mesh = <["x"=2, "y"=2]>

func.func @runs_keep_sharding(
    %x: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %u: tensor<6xf32>) -> tensor<8xf32> {
  %idx = stablehlo.constant dense<[[5], [6], [7], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<8xf32>
  return %s : tensor<8xf32>
}

// CHECK-LABEL: func.func @runs_keep_sharding(
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[FIRST:.+]] = stablehlo.dynamic_update_slice {{.*}} {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
// CHECK-NOT: stablehlo.scatter
// CHECK: stablehlo.dynamic_update_slice %[[FIRST]], {{.*}} {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
// CHECK-NOT: stablehlo.scatter

// A large input dimension (> INT32_MAX) with one run starting past INT32_MAX
// (i64 start) and one starting at 0 (i32 start): dus_to_i32 leaves both alone,
// preserving shardings on both dynamic_update_slice ops.
func.func @large_dim_mixed_start_widths_keep_sharding(
    %x: tensor<2147483656xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %u: tensor<6xf32>) -> tensor<2147483656xf32> {
  %idx = stablehlo.constant dense<[[2147483648], [2147483649], [2147483650], [0], [1], [2]]> : tensor<6x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{
    scatter_dimension_numbers = #stablehlo.scatter<
      inserted_window_dims = [0],
      scatter_dims_to_operand_dims = [0],
      index_vector_dim = 1
    >
  }> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    stablehlo.return %b : tensor<f32>
  }) {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2147483656xf32>, tensor<6x1xi64>, tensor<6xf32>) -> tensor<2147483656xf32>
  return %s : tensor<2147483656xf32>
}

// CHECK-LABEL: func.func @large_dim_mixed_start_widths_keep_sharding(
// CHECK-DAG: %[[C_BIG:.+]] = stablehlo.constant dense<2147483648> : tensor<i64>
// CHECK-DAG: %[[C_ZERO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-NOT: stablehlo.scatter
// CHECK: %[[FIRST:.+]] = stablehlo.dynamic_update_slice {{.*}}, %[[C_BIG]] {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2147483656xf32>, tensor<3xf32>, tensor<i64>) -> tensor<2147483656xf32>
// CHECK: stablehlo.dynamic_update_slice %[[FIRST]], {{.*}}, %[[C_ZERO]] {mhlo.sharding = "{devices=[2]<=[2]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<2147483656xf32>, tensor<3xf32>, tensor<i32>) -> tensor<2147483656xf32>
// CHECK-NOT: stablehlo.scatter
