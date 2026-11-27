// Malformed strategy options are errors, and options the chosen strategy
// ignores draw one warning listing them.

// An unknown strategy.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=beam" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_STRATEGY
// UNKNOWN_STRATEGY: error: distributed-search-strategies: unknown strategy 'beam' (known: mcts, lns)

// The LNS prices units under their fixed plans, their guide or the sparse
// deriver only.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=explored" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EXPLORED_UNITS
// EXPLORED_UNITS: error: distributed-search-strategies: strategy=lns prices units under their fixed plans, their guide or the sparse deriver only, so unit-plans=explored is not supported

// An unknown unit-plans source is an error under the LNS too.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=cheapest" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_UNIT_PLANS
// UNKNOWN_UNIT_PLANS: error: distributed-search-strategies: unknown unit-plans 'cheapest' (known: fixed, explored, guide, sparse)

// Only the LNS reads mask frontiers.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=mcts unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE_MCTS
// GUIDE_MCTS: error: distributed-search-strategies: unit-plans=guide prices units from their mask frontiers, which only strategy=lns reads

// A unit budget whose tile shift would leave int64.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=guide unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_ABOVE
// BUDGET_ABOVE: error: distributed-search-strategies: unit-budget-doublings 63 is outside -62 to 62
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=guide unit-budget-doublings=-63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_BELOW
// BUDGET_BELOW: error: distributed-search-strategies: unit-budget-doublings -63 is outside -62 to 62

// The finishing phase solves units at the guide store's level 1 or 2 only.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=guide finish-level=3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FINISH_LEVEL
// FINISH_LEVEL: error: distributed-search-strategies: finish-level 3 is neither 1 nor 2

// Only the LNS keeps an archive of sparse plans.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=mcts unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_MCTS
// SPARSE_MCTS: error: distributed-search-strategies: unit-plans=sparse prices units from the search's archive of sparse plans, which only strategy=lns keeps

// The sparse path checks its budget doublings as the guide does.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=sparse unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_BUDGET
// SPARSE_BUDGET: error: distributed-search-strategies: unit-budget-doublings 63 is outside -62 to 62

// Under the sparse path the guide's own options are ignored, with a warning,
// and the budget doublings, the unit price check and the atom keys are not.
// RUN: enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=sparse unit-budget-doublings=2 finish-level=2 path-prune=off check-unit-prices=true atom-key=check" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_LNS
// SPARSE_LNS: warning: distributed-search-strategies: strategy=lns ignores finish-level, path-prune{{$}}

// Outside the sparse path the unit price check and the atom keys are
// ignored, with a warning.
// RUN: enzymexlamlir-opt --distributed-search-strategies="strategy=lns check-unit-prices=true atom-key=off" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ONLY
// SPARSE_ONLY: warning: distributed-search-strategies: strategy=lns ignores check-unit-prices, atom-key{{$}}

// An unknown atom-key mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-plans=sparse atom-key=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_ATOM_KEY
// UNKNOWN_ATOM_KEY: error: distributed-search-strategies: unknown atom-key 'sometimes' (known: on, off, check)

// An unknown part-cache mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns part-cache=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PART_CACHE
// UNKNOWN_PART_CACHE: error: distributed-search-strategies: unknown part-cache 'sometimes' (known: on, off, check)

// An unknown path-prune mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns path-prune=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PATH_PRUNE
// UNKNOWN_PATH_PRUNE: error: distributed-search-strategies: unknown path-prune 'sometimes' (known: on, off, check)

// An unknown path-relayout-key mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns path-relayout-key=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PATH_RELAYOUT_KEY
// UNKNOWN_PATH_RELAYOUT_KEY: error: distributed-search-strategies: unknown path-relayout-key 'sometimes' (known: on, off, check)

// An unknown path-tables mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns path-tables=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PATH_TABLES
// UNKNOWN_PATH_TABLES: error: distributed-search-strategies: unknown path-tables 'sometimes' (known: on, off, check)

// An unknown path-term-key mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns path-term-key=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PATH_TERM_KEY
// UNKNOWN_PATH_TERM_KEY: error: distributed-search-strategies: unknown path-term-key 'sometimes' (known: on, off, check)

// An unknown unit-estimates mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns unit-estimates=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_UNIT_ESTIMATES
// UNKNOWN_UNIT_ESTIMATES: error: distributed-search-strategies: unknown unit-estimates 'bogus' (known: charges, none)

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

// Operator lists naming an unknown kind, none, an empty name, or one kind
// twice.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=random,greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_DESTROY
// UNKNOWN_DESTROY: error: distributed-search-strategies: lns-destroys 'random,greedy': unknown 'greedy' (known: random, blamed, opportunity, color-group, operator-neighborhood, fix)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_DESTROYS
// EMPTY_DESTROYS: error: distributed-search-strategies: lns-destroys '': the list is empty
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=random,,blamed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_NAME
// EMPTY_NAME: error: distributed-search-strategies: lns-destroys 'random,,blamed': an empty name
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=blamed,random,blamed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEATED_DESTROY
// REPEATED_DESTROY: error: distributed-search-strategies: lns-destroys 'blamed,random,blamed': 'blamed' given twice

// A destroy list of kinds that can be unavailable only (opportunity, fix):
// the draw would have nothing to fall back on.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=fix" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONDITIONAL_ONLY
// CONDITIONAL_ONLY: error: distributed-search-strategies: lns-destroys 'fix': every destroy listed can be unavailable; list one that always applies too (random, blamed, color-group, operator-neighborhood)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=opportunity" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPPORTUNITY_ONLY
// OPPORTUNITY_ONLY: error: distributed-search-strategies: lns-destroys 'opportunity': every destroy listed can be unavailable
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-destroys=opportunity,fix" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONDITIONAL_PAIR
// CONDITIONAL_PAIR: error: distributed-search-strategies: lns-destroys 'opportunity,fix': every destroy listed can be unavailable
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-repairs=donor" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_REPAIR
// UNKNOWN_REPAIR: error: distributed-search-strategies: lns-repairs 'donor': unknown 'donor' (known: random, greedy, regret)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-repairs=" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_REPAIRS
// EMPTY_REPAIRS: error: distributed-search-strategies: lns-repairs '': the list is empty
// RUN: not enzymexlamlir-opt --distributed-search-strategies="strategy=lns lns-repairs=greedy,greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEATED_REPAIR
// REPEATED_REPAIR: error: distributed-search-strategies: lns-repairs 'greedy,greedy': 'greedy' given twice

// MCTS options given to the LNS are ignored, with a warning; the search runs.
// RUN: enzymexlamlir-opt --distributed-search-strategies="strategy=lns search-rollouts=2 search-samples=5 uct-c=1.0 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IGNORED_UNDER_LNS
// IGNORED_UNDER_LNS: warning: distributed-search-strategies: strategy=lns ignores search-samples, uct-c, check-parts

// The guide's options are ignored under the fixed plans, with a warning.
// RUN: enzymexlamlir-opt --distributed-search-strategies="strategy=lns search-rollouts=2 unit-budget-doublings=2 finish-level=2 frontier-samples=1 frontier-check=true unit-estimates=none" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GUIDE_IGNORED
// GUIDE_IGNORED: warning: distributed-search-strategies: strategy=lns ignores unit-budget-doublings, finish-level, frontier-samples, frontier-check, unit-estimates

// LNS options given to MCTS are ignored, with a warning; the search runs.
// RUN: enzymexlamlir-opt --distributed-search-strategies="search-samples=2 search-rollouts=5 patience=3 binding-start=first-fit lns-destroys=blamed lns-repairs=random unit-budget-doublings=99 frontier-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=IGNORED_UNDER_MCTS
// IGNORED_UNDER_MCTS: warning: distributed-search-strategies: strategy=mcts ignores search-rollouts, patience, binding-start, lns-destroys, lns-repairs, unit-budget-doublings, frontier-check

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
