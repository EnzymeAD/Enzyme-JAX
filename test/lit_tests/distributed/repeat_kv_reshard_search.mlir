// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline=whole-program=true %s | FileCheck %s

// Grouped-query attention scores from a fully sharded KV cache: keys and mask
// are stored with the sequence sharded over "tile"; reshard points on their
// sequence dimension let it be all-gathered, and one on the query heads lets
// them go from "model" to ["model", "tile"], so the KV repeat and the scores
// can run per head.
//
// Each reshard point becomes a non-reducing collective between its argument
// and the kernel; the only reducing collectives are the contraction and the max,
// over axes search may bind.

module {
  sdy.mesh @mesh = <["tile"=2, "model"=2]>
  func.func @main(%q: tensor<4x1x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {}, {}]>}, %k: tensor<2x16x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model"}, {"tile"}, {}]>}, %mask: tensor<1x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"tile"}]>}) -> (tensor<4x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"model", "tile"}, {}]>}) {
    %0 = stablehlo.custom_call @enzymexla_reshard_point(%q) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model", "tile"}, {}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([l, j, k]) {i=4, j=1, k=8, l=4}, custom>} : (tensor<4x1x8xf32>) -> tensor<4x1x8xf32>
    %1 = stablehlo.custom_call @enzymexla_reshard_point(%k) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"model"}, {}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j, k])->([i, l, k]) {i=2, j=16, k=8, l=16}, custom>} : (tensor<2x16x8xf32>) -> tensor<2x16x8xf32>
    %2 = stablehlo.custom_call @enzymexla_reshard_point(%mask) {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=1, j=16, k=16}, custom>} : (tensor<1x16xf32>) -> tensor<1x16xf32>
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
// The queries past their reshard point enter the scores kernel with heads over (KV group,
// repeat), the same two axes the repeated keys and the dot_general use.
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x1x1xf32>, %{{.*}} : tensor<1x1x1xf32>) <[<dim_partitioning_axes = {{\[}}[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0, 3], [], [2]] : unreduced_axes = []>]>
// CHECK: stablehlo.reshape {{.*}}distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}[0, 3], [1], [2]] : unreduced_axes = []>]>
// CHECK: stablehlo.dot_general {{.*}}distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}[0, 3], [], [2]] : unreduced_axes = []>, <dim_partitioning_axes = {{\[}}[0, 3], [1], [2]] : unreduced_axes = []>]>
// CHECK: distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<8>)
// CHECK: stablehlo.reduce
// CHECK: distributed.Collective %{{.*}} reduces (%{{.*}} : !axis.factor_group<16>)
// CHECK-NOT: distributed.Collective
