// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1" --verify-diagnostics %s -o /dev/null
// RUN: enzymexlamlir-opt --verify-diagnostics --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=mcts search-seed=1 search-samples=2" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=mcts search-samples=4" --verify-diagnostics %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=mcts search-seed=1 search-samples=4" --verify-diagnostics %s -o /dev/null

// Reading a leaf's parts needs a call graph without cycles. The search prepares
// the program once before scoring any candidate, for every strategy and with or
// without logging, and a call cycle fails it there, at the call that closes the
// cycle. Here @layer calls itself.
module {
  %0 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %3 = distributed.LogicalMeshAxes 8 : <8>
  %4 = axis.factor %3 : !distributed.logical_mesh_axis<8><8, 1>
  %5 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  "distributed.DistributedFunction"(%5) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "layer", sym_visibility = "private"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%0 : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    // expected-error@+1 {{call cycle through layer}}
    %rec = distributed.DistributedCall @layer (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%5 : !axis.factor_group<8>)
    %8 = distributed.CastLocalToGlobal %rec axes (%0 : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%8 : tensor<8xf32>)
  }) : (!axis.factor_group<8>) -> ()
  "distributed.DistributedFunction"(%5) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%5 : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %7 = distributed.DistributedCall @layer (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%5 : !axis.factor_group<8>)
    %10 = distributed.CastLocalToGlobal %7 axes (%5 : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%10 : tensor<8xf32>)
  }) : (!axis.factor_group<8>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
