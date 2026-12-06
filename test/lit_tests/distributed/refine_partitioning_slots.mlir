// RUN: enzymexlamlir-opt --refine-partitioning-slots --split-input-file %s | FileCheck %s

// A slot mixing a sharded and a local factor is replaced by one slot per run,
// and every index list (kernel boundary and body-op attributes) is remapped to
// the run of new slots. Slots that are purely local or empty are kept as is.
module @mixed_slot {
  func.func @main() {
    return
  }
  %logical = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %devloc = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %lf = axis.factor %logical : !distributed.logical_mesh_axis<2><2, 1>
  %df = axis.factor %devloc : !distributed.device_local_axis<3><3, 1>
  %mixed = axis.product (%df : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>, %lf : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %empty = axis.product ()
  %input = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %r = distributed.DistributedKernel (%input : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    axes (%mixed : !axis.factor_group<6>, %empty : !axis.factor_group<1>) {
  ^bb0(%arg0: tensor<6x1xf32>):
    %t = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<6x1xf32>) -> tensor<1x6xf32>
    distributed.DistributedYield (%t : tensor<1x6xf32>)
  }
}

// CHECK-LABEL: module @mixed_slot {
// CHECK-DAG: %[[LOCAL:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
// CHECK-DAG: %[[SHARD:.*]] = axis.product (%{{.*}} : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
// CHECK-DAG: %[[EMPTY:.*]] = axis.product ()
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x1xf32>) <[<dim_partitioning_axes = {{\[\[0, 1\], \[2\]\]}} : unreduced_axes = []>]>
// CHECK-NEXT: -> (tensor<1x1xf32>) <[<dim_partitioning_axes = {{\[\[2\], \[0, 1\]\]}} : unreduced_axes = []>]>
// CHECK-NEXT: axes (%[[LOCAL]] : !axis.factor_group<3>, %[[SHARD]] : !axis.factor_group<2>, %[[EMPTY]] : !axis.factor_group<1>) {
// CHECK: stablehlo.transpose {{.*}}dim_partitioning_axes = {{\[\[0, 1\], \[2\]\]}}

// -----

// A kernel's slot conflicts are remapped to the slots each listed slot was
// split into, and the pieces of one split slot conflict with each other. The
// pair (0, 2) becomes the pairs of slot 4 with 0 and 1; slots 1 and 3, the
// sharded pieces of the unrelated slots 0 and 1, are not paired.
module @slot_conflicts {
  func.func @main() {
    return
  }
  %first = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %second = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %third = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %firstLocal = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %secondLocal = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %firstFactor = axis.factor %first : !distributed.logical_mesh_axis<2><2, 1>
  %secondFactor = axis.factor %second : !distributed.logical_mesh_axis<2><2, 1>
  %thirdFactor = axis.factor %third : !distributed.logical_mesh_axis<2><2, 1>
  %firstLocalFactor = axis.factor %firstLocal : !distributed.device_local_axis<3><3, 1>
  %secondLocalFactor = axis.factor %secondLocal : !distributed.device_local_axis<3><3, 1>
  %firstMixed = axis.product (%firstLocalFactor : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>, %firstFactor : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %secondMixed = axis.product (%secondLocalFactor : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>, %secondFactor : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %thirdSlot = axis.product (%thirdFactor : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %x = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %y = stablehlo.constant dense<1.0> : tensor<1xf32>
  %r:2 = distributed.DistributedKernel (%x : tensor<1x1xf32>, %y : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>, tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    axes (%firstMixed : !axis.factor_group<6>, %secondMixed : !axis.factor_group<6>, %thirdSlot : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<6x2xf32>, %arg1: tensor<6xf32>):
    %b:2 = stablehlo.optimization_barrier %arg0, %arg1 : tensor<6x2xf32>, tensor<6xf32>
    distributed.DistributedYield (%b#0 : tensor<6x2xf32>, %b#1 : tensor<6xf32>)
  } {distributed.slot_conflicts = [array<i64: 0, 2>]}
}

// CHECK-LABEL: module @slot_conflicts {
// CHECK: distributed.DistributedKernel ({{.*}}) <[<dim_partitioning_axes = {{\[\[0, 1\], \[4\]\]}} : unreduced_axes = []>, <dim_partitioning_axes = {{\[\[2, 3\]\]}} : unreduced_axes = []>]>
// CHECK: } {distributed.slot_conflicts = [array<i64: 0, 1>, array<i64: 0, 4>, array<i64: 1, 4>, array<i64: 2, 3>]}
