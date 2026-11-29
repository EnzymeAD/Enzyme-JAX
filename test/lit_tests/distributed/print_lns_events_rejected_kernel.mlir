// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 events=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNBOUND
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 assignment=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FALLBACK

// negative_events_rejected_kernel: a kernel the per-device lowering rejects
// (see search_lns_bad_candidate.mlir) makes the plan infeasible. Its first and
// last logical axes on the two mesh digits of the 4-way physical axis put a
// mesh digit under a device-local factor of the reversed dimension, so the
// event list is the backend's rejection instead of events.
// CHECK: remark: events infeasible: kernel at {{.*}} can't be priced: {{.*}}this operator's dimension 0 is position-dependent and holds a mesh digit
// CHECK-NOT: remark: events{{$}}
// CHECK-NOT: events match the sum of parts

// negative_unbound_events_rejected_kernel: first-fit puts the two groups on
// the 4-way axis's two mesh digits, as the bound case does, so the unbound
// list is the same rejection.
// UNBOUND: remark: unbound events infeasible: kernel at {{.*}} can't be priced:
// UNBOUND-NOT: shares [

// negative_assignment_rejected_kernel: the same rejection at the median link,
// so the assignment falls back to first-fit, with no charges.
// FALLBACK: remark: assignment fallback: kernel at {{.*}} can't be priced: {{.*}}, links alike, first-fit [0 1] binding [0 1]{{$}}
// FALLBACK-NOT: group 0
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
