// RUN: enzymexlamlir-opt --distributed-lower-kernels=lower-logical-axes=true --split-input-file %s | FileCheck %s

// A dense constant sharded over a physical axis of 2 devices lowers to the
// global literal plus a dynamic_slice of each device's 4-element tile.
module @sharded_dense_constant {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// CHECK-LABEL: module @sharded_dense_constant
// CHECK: axes (%{{.*}}) {
// CHECK: %[[GLOBAL:.*]] = stablehlo.constant dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
// CHECK: %[[TILE:.*]] = stablehlo.dynamic_slice %[[GLOBAL]], %{{.*}}, sizes = [4] : (tensor<8xi32>, tensor<i64>) -> tensor<4xi32>
// CHECK: distributed.DistributedYield (%[[TILE]] : tensor<4xi32>)

// -----

// A splat constant sharded the same way lowers to a local splat.
module @sharded_splat_constant {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<7> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// CHECK-LABEL: module @sharded_splat_constant
// CHECK: axes (%{{.*}}) {
// CHECK-NEXT: %[[SPLAT:.*]] = stablehlo.constant dense<7> : tensor<4xi32>
// CHECK-NEXT: distributed.DistributedYield (%[[SPLAT]] : tensor<4xi32>)

// -----

// A splat constant sharded over a logical slot lowers to a local splat even on
// a synthetic mesh, since every device's tile is the same.
module @sharded_splat_constant_synthetic_mesh {
  func.func @main() {
    return
  }
  %axis = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %factor = axis.factor %axis : !distributed.logical_mesh_axis<2><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<7> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// CHECK-LABEL: module @sharded_splat_constant_synthetic_mesh
// CHECK: axes (%{{.*}}) {
// CHECK-NEXT: %[[SPLAT:.*]] = stablehlo.constant dense<7> : tensor<4xi32>
// CHECK-NEXT: distributed.DistributedYield (%[[SPLAT]] : tensor<4xi32>)

// -----

// A constant whose sharding leaves it whole on every device is unchanged.
module @no_slice_unsharded_constant {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<8xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// CHECK-LABEL: module @no_slice_unsharded_constant
// CHECK: axes (%{{.*}}) {
// CHECK-NEXT: %[[CONSTANT:.*]] = stablehlo.constant
// CHECK-SAME: dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
// CHECK-NEXT: distributed.DistributedYield (%[[CONSTANT]] : tensor<8xi32>)
