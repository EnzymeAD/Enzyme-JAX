// Malformed search options are errors, and options the chosen unit plans
// ignore draw one warning listing them.

// An unknown unit-plans source.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=cheapest" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_UNIT_PLANS
// UNKNOWN_UNIT_PLANS: error: distributed-search-strategies: unknown unit-plans 'cheapest' (known: fixed, sparse)

// A unit budget whose tile shift would leave int64.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_ABOVE
// BUDGET_ABOVE: error: distributed-search-strategies: unit-budget-doublings 63 is outside -62 to 62
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse unit-budget-doublings=-63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_BELOW
// BUDGET_BELOW: error: distributed-search-strategies: unit-budget-doublings -63 is outside -62 to 62

// Under the sparse path the budget doublings, the unit price check and the
// atom keys draw no warning.
// RUN: enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse unit-budget-doublings=2 check-unit-prices=true atom-key=check" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_LNS --allow-empty
// SPARSE_LNS-NOT: warning

// Outside the sparse path the unit price check and the atom keys are
// ignored, with a warning.
// RUN: enzymexlamlir-opt --distributed-search-strategies="unit-plans=fixed check-unit-prices=true atom-key=off" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ONLY
// SPARSE_ONLY: warning: distributed-search-strategies: unit-plans=fixed ignores check-unit-prices, atom-key{{$}}

// An unknown atom-key mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse atom-key=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_ATOM_KEY
// UNKNOWN_ATOM_KEY: error: distributed-search-strategies: unknown atom-key 'sometimes' (known: on, off, check)

// An unknown part-cache mode.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="part-cache=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PART_CACHE
// UNKNOWN_PART_CACHE: error: distributed-search-strategies: unknown part-cache 'sometimes' (known: on, positional, off, check)

// An unknown forced part key fault.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="part-cache=check force-part-key-fault=slot" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PART_KEY_FAULT
// UNKNOWN_PART_KEY_FAULT: error: distributed-search-strategies: unknown force-part-key-fault 'slot' (known: kernel, edge, carries)

// A forced part key fault that nothing compares with a fresh read is an
// error: under part-cache=on or positional with no candidate log,
// memory-check or check-parts, and under part-cache=off, which keeps no keys.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="force-part-key-fault=kernel" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART_KEY_FAULT_UNCHECKED
// PART_KEY_FAULT_UNCHECKED: error: distributed-search-strategies: force-part-key-fault=kernel is unchecked: it needs part-cache=check, or part-cache=on or positional with a candidate log, memory-check or check-parts
// RUN: not enzymexlamlir-opt --distributed-search-strategies="part-cache=positional force-part-key-fault=kernel" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART_KEY_FAULT_POSITIONAL
// PART_KEY_FAULT_POSITIONAL: error: distributed-search-strategies: force-part-key-fault=kernel is unchecked
// RUN: not enzymexlamlir-opt --distributed-search-strategies="part-cache=off memory-check=true force-part-key-fault=edge" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PART_KEY_FAULT_CACHE_OFF
// PART_KEY_FAULT_CACHE_OFF: error: distributed-search-strategies: force-part-key-fault=edge is unchecked

// An unknown start binding.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="binding-start=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_BINDING_START
// UNKNOWN_BINDING_START: error: distributed-search-strategies: unknown binding-start 'sometimes' (known: assignment, first-fit)

// An unknown patience scope.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="patience-scope=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_PATIENCE_SCOPE
// UNKNOWN_PATIENCE_SCOPE: error: distributed-search-strategies: unknown patience-scope 'sometimes' (known: overall, episode)

// An unknown rollout order.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="rollout-order=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_ROLLOUT_ORDER
// UNKNOWN_ROLLOUT_ORDER: error: distributed-search-strategies: unknown rollout-order 'sometimes' (known: list, greedy, greedy-walk)

// An unknown memory screen.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="memory-screen=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_MEMORY_SCREEN
// UNKNOWN_MEMORY_SCREEN: error: distributed-search-strategies: unknown memory-screen 'sometimes' (known: dominance, off)

// An unknown memory entry, no entry draws, an entry group share outside
// [0, 1], and a memory margin outside [0, 1).
// RUN: not enzymexlamlir-opt --distributed-search-strategies="memory-entry=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_MEMORY_ENTRY
// UNKNOWN_MEMORY_ENTRY: error: distributed-search-strategies: unknown memory-entry 'sometimes' (known: fit, off)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="entry-draws=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_ENTRY_DRAWS
// NO_ENTRY_DRAWS: error: distributed-search-strategies: entry-draws must be positive
// RUN: not enzymexlamlir-opt --distributed-search-strategies="entry-group-share=-0.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ENTRY_GROUP_SHARE
// ENTRY_GROUP_SHARE: error: distributed-search-strategies: entry-group-share must be in [0, 1], got -0.5
// RUN: not enzymexlamlir-opt --distributed-search-strategies="memory-margin=-0.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MEMORY_MARGIN
// MEMORY_MARGIN: error: distributed-search-strategies: memory-margin must be in [0, 1), got -0.5

// An unknown memory repair, and a pressure band share outside [0, 1].
// RUN: not enzymexlamlir-opt --distributed-search-strategies="memory-repair=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_MEMORY_REPAIR
// UNKNOWN_MEMORY_REPAIR: error: distributed-search-strategies: unknown memory-repair 'sometimes' (known: pressure, off)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="pressure-band-share=1.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRESSURE_BAND_SHARE
// PRESSURE_BAND_SHARE: error: distributed-search-strategies: pressure-band-share must be in [0, 1], got 1.5

// An unknown early-stop mode, an epsilon outside [0, 1), a negative or
// non-finite factor or floor in seconds, and a min stall, idle moves or floor
// in rollouts past an unsigned count.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop=sometimes" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_EARLY_STOP
// UNKNOWN_EARLY_STOP: error: distributed-search-strategies: unknown early-stop 'sometimes' (known: on, off, check)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-epsilon=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_EPSILON
// EARLY_STOP_EPSILON: error: distributed-search-strategies: early-stop-epsilon must be in [0, 1), got 1
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-factor=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_FACTOR
// EARLY_STOP_FACTOR: error: distributed-search-strategies: early-stop-factor must be finite and non-negative, got -1
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-factor=inf" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_FACTOR_INFINITE
// EARLY_STOP_FACTOR_INFINITE: error: distributed-search-strategies: early-stop-factor must be finite and non-negative, got inf
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-min-stall=4294967296" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_MIN_STALL
// EARLY_STOP_MIN_STALL: error: distributed-search-strategies: early-stop-min-stall must be at most 4294967295, got 4294967296
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-idle-moves=4294967296" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_IDLE_MOVES
// EARLY_STOP_IDLE_MOVES: error: distributed-search-strategies: early-stop-idle-moves must be at most 4294967295, got 4294967296
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-min-seconds=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_MIN_SECONDS
// EARLY_STOP_MIN_SECONDS: error: distributed-search-strategies: early-stop-min-seconds must be finite and non-negative, got -1
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-min-seconds=inf" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_MIN_SECONDS_INFINITE
// EARLY_STOP_MIN_SECONDS_INFINITE: error: distributed-search-strategies: early-stop-min-seconds must be finite and non-negative, got inf
// RUN: not enzymexlamlir-opt --distributed-search-strategies="early-stop-min-rollouts=4294967296" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLY_STOP_MIN_ROLLOUTS
// EARLY_STOP_MIN_ROLLOUTS: error: distributed-search-strategies: early-stop-min-rollouts must be at most 4294967295, got 4294967296

// A forced pricing fault names a known check, and a known phase after '@'.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse force-pricing-fault=cost" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_FORCED_CHECK
// UNKNOWN_FORCED_CHECK: error: distributed-search-strategies: unknown force-pricing-fault 'cost' (known: atom-key, sparse-reprice, each optionally followed by @start, @candidate or @estimate)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse force-pricing-fault=atom-key@walk" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_FORCED_PHASE
// UNKNOWN_FORCED_PHASE: error: distributed-search-strategies: unknown force-pricing-fault 'atom-key@walk'

// A forced pricing fault that can never fire is an error: its check is not
// in its check mode, or the search's other options leave its phase without
// unit prices.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse binding-start=first-fit force-pricing-fault=sparse-reprice@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FORCED_START_FIRST_FIT
// FORCED_START_FIRST_FIT: error: distributed-search-strategies: force-pricing-fault=sparse-reprice@start can never fire: the check is confined to the start bindings' assignments, which binding-start=first-fit doesn't make
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse lns-destroys=random,blamed lns-repairs=random force-pricing-fault=sparse-reprice@estimate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FORCED_ESTIMATE_NO_MOVES
// FORCED_ESTIMATE_NO_MOVES: error: distributed-search-strategies: force-pricing-fault=sparse-reprice@estimate can never fire: the check is confined to the gain estimates, which no destroy or repair of lns-destroys and lns-repairs makes
// RUN: not enzymexlamlir-opt --distributed-search-strategies="unit-plans=sparse force-pricing-fault=atom-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FORCED_ATOM_KEY_OFF
// FORCED_ATOM_KEY_OFF: error: distributed-search-strategies: force-pricing-fault=atom-key can never fire: the check needs unit-plans=sparse with atom-key=check

// A budget of no rollouts.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="search-rollouts=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ZERO_ROLLOUTS
// ZERO_ROLLOUTS: error: distributed-search-strategies: search-rollouts must be positive

// A destroy fraction of 0 and one above 1.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="destroy-fraction=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESTROY_ZERO
// DESTROY_ZERO: error: distributed-search-strategies: destroy-fraction must be in (0, 1], got 0
// RUN: not enzymexlamlir-opt --distributed-search-strategies="destroy-fraction=1.5" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DESTROY_ABOVE_ONE
// DESTROY_ABOVE_ONE: error: distributed-search-strategies: destroy-fraction must be in (0, 1], got 1.5

// Operator lists naming an unknown kind, none, an empty name, or one kind
// twice.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=random,greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_DESTROY
// UNKNOWN_DESTROY: error: distributed-search-strategies: lns-destroys 'random,greedy': unknown 'greedy' (known: random, blamed, opportunity, color-group, operator-neighborhood, fix)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_DESTROYS
// EMPTY_DESTROYS: error: distributed-search-strategies: lns-destroys '': the list is empty
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=random,,blamed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_NAME
// EMPTY_NAME: error: distributed-search-strategies: lns-destroys 'random,,blamed': an empty name
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=blamed,random,blamed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEATED_DESTROY
// REPEATED_DESTROY: error: distributed-search-strategies: lns-destroys 'blamed,random,blamed': 'blamed' given twice

// A destroy list of kinds that can be unavailable only (opportunity, fix):
// the draw would have nothing to fall back on.
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=fix" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONDITIONAL_ONLY
// CONDITIONAL_ONLY: error: distributed-search-strategies: lns-destroys 'fix': every destroy listed can be unavailable; list one that always applies too (random, blamed, color-group, operator-neighborhood)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=opportunity" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPPORTUNITY_ONLY
// OPPORTUNITY_ONLY: error: distributed-search-strategies: lns-destroys 'opportunity': every destroy listed can be unavailable
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-destroys=opportunity,fix" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CONDITIONAL_PAIR
// CONDITIONAL_PAIR: error: distributed-search-strategies: lns-destroys 'opportunity,fix': every destroy listed can be unavailable
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-repairs=donor" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN_REPAIR
// UNKNOWN_REPAIR: error: distributed-search-strategies: lns-repairs 'donor': unknown 'donor' (known: random, greedy, regret)
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-repairs=" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY_REPAIRS
// EMPTY_REPAIRS: error: distributed-search-strategies: lns-repairs '': the list is empty
// RUN: not enzymexlamlir-opt --distributed-search-strategies="lns-repairs=greedy,greedy" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPEATED_REPAIR
// REPEATED_REPAIR: error: distributed-search-strategies: lns-repairs 'greedy,greedy': 'greedy' given twice

// The sparse path's budget doublings and forced faults are ignored under the
// fixed plans, with a warning.
// RUN: enzymexlamlir-opt --distributed-search-strategies="unit-plans=fixed search-rollouts=2 unit-budget-doublings=2 force-pricing-fault=atom-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIXED_IGNORED
// FIXED_IGNORED: warning: distributed-search-strategies: unit-plans=fixed ignores unit-budget-doublings, force-pricing-fault{{$}}

// A module without a function @main is reported.
// RUN: echo 'distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]' | not enzymexlamlir-opt --distributed-search-strategies="search-rollouts=2" -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO_MAIN
// NO_MAIN: error: the prepared program needs a function @main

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
