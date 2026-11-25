// Malformed strategy options are errors, and options the chosen strategy
// ignores draw one warning listing them.

// An unknown strategy.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=beam" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_STRATEGY
// UNKNOWN_STRATEGY: error: distributed-search-strategies: unknown strategy 'beam' (known: mcts, lns)

// The LNS prices units under their fixed plans only.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=explored" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXPLORED_UNITS
// EXPLORED_UNITS: error: distributed-search-strategies: strategy=lns prices units under their fixed plans only, so unit-plans=explored is not supported

// An unknown unit-plans source is an error under the LNS too.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=cheapest" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_UNIT_PLANS
// UNKNOWN_UNIT_PLANS: error: distributed-search-strategies: unknown unit-plans 'cheapest' (known: fixed, explored)

// An unknown part-cache mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns part-cache=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PART_CACHE
// UNKNOWN_PART_CACHE: error: distributed-search-strategies: unknown part-cache 'sometimes' (known: on, off, check)

// An unknown start binding.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns binding-start=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_BINDING_START
// UNKNOWN_BINDING_START: error: distributed-search-strategies: unknown binding-start 'sometimes' (known: assignment, first-fit)

// A budget of no rollouts.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns search-rollouts=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ZERO_ROLLOUTS
// ZERO_ROLLOUTS: error: distributed-search-strategies: search-rollouts must be positive

// A destroy fraction of 0 and one above 1.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns destroy-fraction=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESTROY_ZERO
// DESTROY_ZERO: error: distributed-search-strategies: destroy-fraction must be in (0, 1], got 0
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns destroy-fraction=1.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESTROY_ABOVE_ONE
// DESTROY_ABOVE_ONE: error: distributed-search-strategies: destroy-fraction must be in (0, 1], got 1.5

// A finish fraction of 1 leaves the search no rollouts.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns finish-fraction=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FINISH_ONE
// FINISH_ONE: error: distributed-search-strategies: finish-fraction must be in [0, 1), got 1

// MCTS options given to the LNS are ignored, with a warning; the search runs.
// RUN: enzymexlamlir-opt --distributed-search-strategies="strategy=lns search-rollouts=2 search-samples=5 uct-c=1.0 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IGNORED_UNDER_LNS
// IGNORED_UNDER_LNS: warning: distributed-search-strategies: strategy=lns ignores search-samples, uct-c, check-parts

// LNS options given to MCTS are ignored, with a warning; the search runs.
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-samples=2 search-rollouts=5 patience=3 binding-start=first-fit" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IGNORED_UNDER_MCTS
// IGNORED_UNDER_MCTS: warning: distributed-search-strategies: strategy=mcts ignores search-rollouts, patience, binding-start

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
