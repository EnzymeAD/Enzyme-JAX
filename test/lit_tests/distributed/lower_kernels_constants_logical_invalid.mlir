// RUN: enzymexlamlir-opt --distributed-lower-kernels=lower-logical-axes=false --verify-diagnostics %s

// A dense constant strided by a logical factor that isn't lowered is rejected.
module @negative_dense_constant_logical_not_lowered {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %axes = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %held = axis.factor %axes : !distributed.physical_comm_axis<4, 1><4, 1>
  %logical_axis = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %logical = axis.factor %logical_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_logical = axis.product (%logical : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %slot_held = axis.product (%held : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_logical : !axis.factor_group<2>, %slot_held : !axis.factor_group<4>) {
    // expected-error @+1 {{can't slice this sharded constant: dimension 0 lists a factor that stays on the device}}
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}
