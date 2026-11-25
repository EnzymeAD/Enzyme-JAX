// A move's child replaces the current plan when it is not worse: a tie is
// accepted, and an infeasible child never replaces a feasible current plan.
// The kernel reverses a dimension that a logical axis of extent 3 (major) and
// one of extent 2 (minor) partition, on a 2-device mesh, so two plans are
// legal: nothing sharded, which starts the search, and the minor axis on the
// mesh digit, which the lowering rejects as in search_lns_bad_candidate.mlir
// and is infeasible here under fail-on-bad-candidate=false. With patience
// above the move count there are no restarts, so the current plan only ever
// changes by acceptance. From nothing sharded, each child is nothing sharded
// again or the rejected plan, each with probability 1/2, so 100 moves meet
// both with probability above 1 - 2^-99:
// - a tie has been accepted, so accepted exceeds the new bests (of which
//   there are none, the start plan being the only feasible one);
// - the rejected plan has been met and turned down, so accepted is below the
//   moves.
// RUN: enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns search-moves=100 patience=1000 fail-on-bad-candidate=false log-progress=true" %s -o /dev/null 2> %t.accept
// RUN: FileCheck %s --check-prefix=ACCEPT < %t.accept
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves, .*, \([0-9]*\) new bests, \([0-9]*\) accepted,.*/\1 \2 \3/p' %t.accept | awk '{ print ($3 > $2) && ($3 < $1) }')" = 1
// ACCEPT: distributed-search-strategies: lns: 2 rollouts, 100 moves, 99 met-plan hits, 0 restarts,

module {
  %a_axis = distributed.LogicalMeshAxes 3 : <3>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<3><3, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<3>, 3, 1>)
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %all = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<3>, 3, 1>, %b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a, %slot_b) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, function_type = (tensor<6xf32>) -> tensor<6xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<6xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%all : !axis.factor_group<6>) : tensor<6xf32> -> tensor<1xf32>
    %7 = distributed.DistributedKernel (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<3>, %slot_b : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<6xf32>):
      %9 = stablehlo.reverse %arg1, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<6xf32>
      distributed.DistributedYield (%9 : tensor<6xf32>)
    }
    %8 = distributed.CastLocalToGlobal %7 axes (%all : !axis.factor_group<6>) : tensor<1xf32> -> tensor<6xf32>
    distributed.DistributedYield (%8 : tensor<6xf32>)
  }) : (!axis.factor_group<3>, !axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
