// A plan met before costs no rollout. The program has one logical axis of
// extent 2 on a 2-device mesh, so exactly two plans are legal: nothing sharded,
// and the axis on the mesh digit. However many moves the search makes, it
// evaluates at most those two, and every other evaluation is a met-plan hit
// (the early stop is off, so that the search makes every move):
// plans plus hits count the start plan, one child per move and one plan per
// restart.
// RUN: enzymexlamlir-opt --verify-each --distributed-search-strategies="search-rollouts=50 search-moves=200 log-progress=true early-stop=off" %s -o /dev/null 2> %t.memo
// RUN: FileCheck %s --check-prefix=MEMO_TINY < %t.memo
// RUN: test $(sed -n 's/.* lns: .*, \([0-9]*\) plans,.*/\1/p' %t.memo) -le 2
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves, \([0-9]*\) met-plan hits, \([0-9]*\) restarts, .*, \([0-9]*\) plans,.*/\4 \1 \2 \3/p' %t.memo | awk '{ print $1 + $3 - 1 - $2 - $4 }')" = 0
// MEMO_TINY: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 200 moves,

// With patience 0 every move without a new best is followed by a restart, so
// restarts and new bests add up to the moves, all 200 with the early stop off.
// RUN: enzymexlamlir-opt --verify-each --distributed-search-strategies="search-rollouts=50 search-moves=200 patience=0 log-progress=true early-stop=off" %s -o /dev/null 2> %t.patience
// RUN: FileCheck %s --check-prefix=PATIENCE_ZERO < %t.patience
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves, [0-9]* met-plan hits, \([0-9]*\) restarts, \([0-9]*\) new bests.*/\1 \2 \3/p' %t.patience | awk '{ print $2 + $3 - $1 }')" = 0
// PATIENCE_ZERO: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 200 moves,

module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<2xf32>) -> tensor<2xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>) : tensor<2xf32> -> tensor<1xf32>
    %7 = distributed.DistributedKernel (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<2xf32>):
      %9 = stablehlo.negate %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<2xf32>
      distributed.DistributedYield (%9 : tensor<2xf32>)
    }
    %8 = distributed.CastLocalToGlobal %7 axes (%slot_a : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
    distributed.DistributedYield (%8 : tensor<2xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
