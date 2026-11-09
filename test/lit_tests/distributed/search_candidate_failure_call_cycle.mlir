// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=beam beam-size=4" --verify-diagnostics %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=mcts search-samples=4" --verify-diagnostics %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-strategy=random search-samples=4" --verify-diagnostics %s -o /dev/null

// A candidate whose lowered module has an infeasible schedule graph fails like
// one whose pipeline fails. No pass reports the graph failure, so the search
// reports it, then names the candidate. Here @layer calls itself, so every
// candidate has a call cycle. The input is distributed IR in which @main calls
// @layer, and @layer calls itself.

// expected-error@+2 {{schedule graph infeasible (infeasible callee layer: call cycle through layer)}}
// expected-error@+1 {{failing outright because fail-on-bad-candidate is set and search candidate uid=}}
module {
  %0 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %1 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %2 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %3 = distributed.LogicalMeshAxes 8 : <8>
  %4 = axis.factor %3 : !distributed.logical_mesh_axis<8><8, 1>
  %5 = axis.product (%4 : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  "distributed.DistributedFunction"(%5) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "layer", sym_visibility = "private"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%0 : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %rec = distributed.DistributedCall @layer (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%5 : !axis.factor_group<8>)
    %7 = distributed.DistributedKernel (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%1 : !axis.factor_group<8>) {
    ^bb0(%arg1: tensor<8xf32>):
      %9 = stablehlo.negate %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i])->([i]) {i=8}>} : tensor<8xf32>
      distributed.DistributedYield (%9 : tensor<8xf32>)
    }
    %8 = distributed.CastLocalToGlobal %7 axes (%2 : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%8 : tensor<8xf32>)
  }) : (!axis.factor_group<8>) -> ()
  "distributed.DistributedFunction"(%5) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%5 : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %7 = distributed.DistributedCall @layer (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%5 : !axis.factor_group<8>)
    %8 = distributed.AnchorPartitioning %7 axes (%5 : !axis.factor_group<8>) : tensor<1xf32>
    %9 = distributed.DistributedCall @layer (%8 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%5 : !axis.factor_group<8>)
    %10 = distributed.CastLocalToGlobal %9 axes (%5 : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%10 : tensor<8xf32>)
  }) : (!axis.factor_group<8>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}


