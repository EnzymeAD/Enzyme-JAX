// RUN: enzymexlamlir-opt --shardy-to-distributed-pipeline %s | FileCheck %s

// Grouped-query attention scores from a fully sharded KV cache: keys and mask
// are stored with the sequence sharded over "tile" and are all-gathered, and
// the query heads are sliced from "model" to ["model", "tile"], so the KV
// repeat and the scores can run per head.
//
// Each reshard becomes a non-reducing collective between its argument and
// the kernel; the only reducing collectives are the contraction and the max,
// over axes search may bind.

module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func @main(%q: tensor<4x1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}, {}]>}, %k: tensor<2x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {"tile"}, {}]>}, %mask: tensor<1x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"tile"}]>}) -> (tensor<4x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model", "tile"}, {}]>}) {
    %0 = sdy.reshard %q <@mesh, [{"model", "tile"}, {}, {}]> : tensor<4x1x8xf32>
    %1 = sdy.reshard %k <@mesh, [{"model"}, {}, {}]> : tensor<2x16x8xf32>
    %2 = sdy.reshard %mask <@mesh, [{}, {}]> : tensor<1x16xf32>
    %3 = stablehlo.broadcast_in_dim %1, dims = [0, 2, 3] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model"}, {"tile"}, {}, {}]>]>} : (tensor<2x16x8xf32>) -> tensor<2x2x16x8xf32>
    %4 = stablehlo.reshape %3 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}, {}]>]>} : (tensor<2x2x16x8xf32>) -> tensor<4x16x8xf32>
    %5 = stablehlo.dot_general %0, %4, batching_dims = [0] x [0], contracting_dims = [2] x [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}, {}]>]>} : (tensor<4x1x8xf32>, tensor<4x16x8xf32>) -> tensor<4x1x16xf32>
    %6 = stablehlo.broadcast_in_dim %2, dims = [1, 2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}, {}]>]>} : (tensor<1x16xf32>) -> tensor<4x1x16xf32>
    %7 = stablehlo.add %5, %6 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}, {}]>]>} : tensor<4x1x16xf32>
    %8 = sdy.constant dense<0xFF800000> : tensor<f32>
    %9 = stablehlo.reduce(%7 init: %8) applies stablehlo.maximum across dimensions = [2] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}]>]>} : (tensor<4x1x16xf32>, tensor<f32>) -> tensor<4x1xf32>
    return %9 : tensor<4x1xf32>
  }
}

// CHECK: ^bb0(%[[Q:.*]]: tensor<4x1x8xf32>, %[[K:.*]]: tensor<2x16x8xf32>, %[[MASK:.*]]: tensor<1x16xf32>):
// CHECK-DAG: %[[MASKL:.*]] = distributed.CastGlobalToLocal %[[MASK]]
// CHECK-DAG: %[[KL:.*]] = distributed.CastGlobalToLocal %[[K]]
// CHECK-DAG: %[[QL:.*]] = distributed.CastGlobalToLocal %[[Q]]
// CHECK: distributed.Collective %[[KL]] {{.*}} reduces ()
// CHECK: distributed.Collective %[[QL]] {{.*}} reduces ()
// CHECK: distributed.Collective %[[MASKL]] {{.*}} reduces ()
// The resharded queries enter the scores kernel with heads over (KV group,
// repeat), the same two axes the repeated keys and the dot_general use.
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x1x1xf32>, %{{.*}} : tensor<1x1x1xf32>) <[<dim_partitioning_axes = {{\[}}[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0, 3], [], [2]] : unreduced_axes = []>]>
// CHECK: stablehlo.reshape {{.*}}distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}[0, 3], [1], [2]] : unreduced_axes = []>]>
// CHECK: stablehlo.dot_general {{.*}}distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}[0, 3], [], [2]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0, 3], [1], [2]] : unreduced_axes = []>]>
// CHECK: distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<8>)
// CHECK: stablehlo.reduce
// CHECK: distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<16>)
// CHECK-NOT: distributed.Collective
