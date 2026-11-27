// A program whose every plan is infeasible ends in the no-viable-candidate
// error, which names the first plan's reason. Its unit (as in
// search_unit_kernel_rejection.mlir) is a negate with no derivation rules, so
// the fixed plan refuses it whatever the plan.
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns search-rollouts=20" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=INFEASIBLE_ALL
// INFEASIBLE_ALL: error: distributed-search-strategies: no viable candidate found (every plan the search evaluated was infeasible; the first: kernel at {{.*}} can't be priced: {{.*}}a derivation unit's operator (sdy.stablehlo.negate) has no derivation rules
// INFEASIBLE_ALL-NOT: failing outright

// sparse_no_derivation: under unit-plans=sparse the same unit has no
// derivation unit, which is not a refusal: the search fails on its first plan
// as a bad candidate rather than calling every plan infeasible.
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=20" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_NO_DERIVATION
// SPARSE_NO_DERIVATION: error: distributed-search-strategies: lns candidate 1 (plan []) can't be priced: {{.*}}segment plans are for operators of registered grammar kinds
// SPARSE_NO_DERIVATION-NOT: no viable candidate

// Under a logging root, Main/info.json is written although the search fails,
// with every rollout counted infeasible.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --set-distributed-logging="root=%t.dir module-name=infmod" --distributed-search-strategies="strategy=lns search-rollouts=20" %s -o /dev/null
// RUN: cat %t.dir/infmod-*/Main/info.json | FileCheck %s --check-prefix=INFEASIBLE_MAIN_INFO
// INFEASIBLE_MAIN_INFO: "input_module_name":"infmod"
// INFEASIBLE_MAIN_INFO-SAME: "infeasible":[[ROLLOUTS:[1-9][0-9]*]],
// INFEASIBLE_MAIN_INFO-SAME: "rollouts":[[ROLLOUTS]],


// Every current plan is infeasible, so it has no credit or blame and the
// blamed destroy takes the random destroy's sample: a blamed-only search
// counts every move as blamed and prints what a random-only one prints.
// RUN: rm -rf %t.blamed.dir && mkdir -p %t.blamed.dir
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --set-distributed-logging="root=%t.blamed.dir module-name=infmod" --distributed-search-strategies="strategy=lns search-rollouts=20 search-moves=100 lns-destroys=blamed log-progress=true" %s -o /dev/null 2> %t.blamed
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns search-rollouts=20 search-moves=100 lns-destroys=random log-progress=true" %s -o /dev/null 2> %t.random
// RUN: diff %t.blamed %t.random
// RUN: cat %t.blamed.dir/infmod-*/Main/info.json | FileCheck %s --check-prefix=INFEASIBLE_BLAMED
// INFEASIBLE_BLAMED: "destroys":{"blamed":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]},
// INFEASIBLE_BLAMED-SAME: "moves":[[MOVES]],

// An infeasible current plan has no model time to gain on, so the fix
// destroy is never available: every move is the random destroy's.
// RUN: rm -rf %t.fix.dir && mkdir -p %t.fix.dir
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --set-distributed-logging="root=%t.fix.dir module-name=infmod" --distributed-search-strategies="strategy=lns search-rollouts=20 search-moves=100 lns-destroys=fix,random" %s -o /dev/null
// RUN: cat %t.fix.dir/infmod-*/Main/info.json | FileCheck %s --check-prefix=INFEASIBLE_FIX
// INFEASIBLE_FIX: "fix":{"unavailable":{{[1-9][0-9]*}},"used":0},{{.*}}"random":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]}}
// INFEASIBLE_FIX-SAME: "moves":[[MOVES]],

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
