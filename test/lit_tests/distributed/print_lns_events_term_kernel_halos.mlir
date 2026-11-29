// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;0 binding=0,1 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s

// A stencil term kernel held over a mesh axis of 4: its halos are two ±1
// shifts, both after the run slicing the halo slabs and neither waiting on
// the other, so the rollout starts them together and takes less than the sum
// of parts. print_lns_events_term_pieces.mlir has the other term kernel
// cases, on one mesh digit.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event [[SLABS:[0-9]+]]: kernel step [[STEP:[0-9]+]] piece 0
// CHECK-NEXT: event [[LEFT:[0-9]+]]: permute step [[STEP]] piece 1 chain 0 {{.*}} after [[SLABS]] carries
// CHECK-NEXT: event [[RIGHT:[0-9]+]]: permute step [[STEP]] piece 2 chain 0 {{.*}} after [[SLABS]] carries
// CHECK: remark: events match the sum of parts
// CHECK: {{^}}  event [[LEFT]]: start [[START:[0-9]+]] finish
// CHECK-NEXT: {{^}}  event [[RIGHT]]: start [[START]] finish
// CHECK: remark: rollout is below the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 16 : <16>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<16xf32>, %arg1: tensor<3xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
    %4 = distributed.DistributedKernel (%0 : tensor<1xf32>, %arg1 : tensor<3xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<16>) {
    ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<3xf32>):
      %t = distributed.Term "stencil"(%arg2, %arg3) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>
      distributed.DistributedYield (%t : tensor<16xf32>)
    }
    %5 = distributed.CastLocalToGlobal %4 axes (%slot_a : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
    distributed.DistributedYield (%5 : tensor<16xf32>)
  }) : (!axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
}
