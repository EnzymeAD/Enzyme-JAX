// RUN: enzymexlamlir-opt --verify-diagnostics --distributed-search-strategies="strategy=mcts position-prior=bogus" %s -o /dev/null

// An unknown position-prior name is rejected.
// expected-error@+1 {{unknown position-prior 'bogus' (known: uniform)}}
module {
  %0 = distributed.LogicalMeshAxes 8 : !distributed.logical_mesh_axis<8>
  %1 = axis.factor %0 : !distributed.logical_mesh_axis<8> <8, 1>
  %2 = axis.product (%1 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
