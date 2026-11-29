// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s

// negative_rollout_rejected_kernel: a kernel the per-device lowering rejects
// (see search_lns_bad_candidate.mlir) makes the plan infeasible, so the rollout
// simulates nothing and reports the rejection.
// CHECK: remark: rollout infeasible: kernel at {{.*}} can't be priced: {{.*}}this operator's dimension 0 is position-dependent and holds a mesh digit
// CHECK-NOT: remark: rollout time

// negative_heuristics_rejected_kernel: the same infeasible plan has no credit
// or blame.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 heuristics=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=HEURISTICS
// HEURISTICS: remark: heuristics infeasible: kernel at {{.*}} can't be priced: {{.*}}this operator's dimension 0 is position-dependent and holds a mesh digit
// HEURISTICS-NOT: remark: heuristics{{$}}

// negative_fixes_rejected_kernel: the same infeasible plan has no model time
// to gain on, so no exchange is ranked.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 fixes=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FIXES
// FIXES: remark: fixes model inf
// FIXES-NOT: chain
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
      %9 = stablehlo.reverse %arg1, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<8xf32>
      distributed.DistributedYield (%9 : tensor<8xf32>)
    }
    %8 = distributed.CastLocalToGlobal %7 axes (%all : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%8 : tensor<8xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
}
