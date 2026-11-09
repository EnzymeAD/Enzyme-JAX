// RUN: enzymexlamlir-opt --distributed-lower-kernels=lower-logical-axes=true --split-input-file --verify-diagnostics %s

// A dense constant sharded over a logical slot is rejected: its kernel lowers
// on a synthetic mesh, whose partition_id is not a real device position, so
// no slice would pick the right tile.
module @negative_dense_constant_synthetic_mesh {
  func.func @main() {
    return
  }
  %axis = distributed.LogicalMeshAxes 2 : !distributed.logical_mesh_axis<2>
  %factor = axis.factor %axis : !distributed.logical_mesh_axis<2><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    // expected-error @+1 {{can't slice this sharded constant: its kernel's mesh has no device numbering}}
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// -----

// A sharded dense constant nested in a while region on a physical mesh: the
// partition_id its slice reads could not be hoisted out of the kernel.
module @negative_dense_constant_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      // expected-error @+1 {{can't slice this sharded constant: it is nested in a region}}
      %k = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
      %bound = stablehlo.constant dense<3> : tensor<i32>
      %lt = stablehlo.compare LT, %i, %bound : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i32>
      %next = stablehlo.add %i, %one : tensor<i32>
      stablehlo.return %next : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}
