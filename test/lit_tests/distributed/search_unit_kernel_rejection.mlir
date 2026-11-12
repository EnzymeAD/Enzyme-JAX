// RUN: enzymexlamlir-opt --verify-each --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 max-decision-extent=2" --verify-diagnostics %s -o /dev/null

// A derivation unit is priced from its fixed plan, so a unit with no plan
// fails the candidate holding it: the error names the candidate, the kernel and
// why it has no plan, and by default ends the search. The module is hand-built
// because clustering marks only operators whose chosen derivation differs from
// their base case. Its unit is an elementwise negate, which any candidate could
// price as an ordinary kernel but which has no derivation rules, so the unit
// mark is the only reason for the failure.
// expected-error-re@+2 {{search candidate uid={{[0-9]+}}: kernel at {{.*}} can't be priced: {{.*}}a derivation unit's operator (sdy.stablehlo.negate) has no derivation rules}}
// expected-error@+1 {{failing outright because fail-on-bad-candidate is set and search candidate uid=}}
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %c_axis = distributed.LogicalMeshAxes 2 : <2>
  %c = axis.factor %c_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_c = axis.product (%c : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %all = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %c : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a, %slot_b, %slot_c) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%all : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %7 = distributed.DistributedKernel (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_c : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<8xf32>):
      %9 = stablehlo.negate %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<8xf32>
      distributed.DistributedYield (%9 : tensor<8xf32>)
    } {distributed.derivation_unit}
    %8 = distributed.CastLocalToGlobal %7 axes (%all : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%8 : tensor<8xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
}
