// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0;2 binding=0,1 gains=true remove=2@1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNPRICEABLE

// unpriceable: print_lns_events_rejected_kernel.mlir's kernel, which the
// per-device lowering rejects with its first and last logical axes on the
// two mesh digits of the 4-way physical axis. The parent plan {0} {2} is that
// rejected plan, so its rollout is infeasible: every step counts as critical
// and no opportunity is listed. The draft {0} prices; adding axis 2 back
// gives the rejection again, so that gain is unpriceable, while axis 1's is
// not.
// UNPRICEABLE: remark: gains draft [2:{0}] hints [0] model
// UNPRICEABLE-NEXT: 1:2 into new: gain {{[0-9.e-]+}} saved
// UNPRICEABLE-NEXT: 1:2 regret
// UNPRICEABLE-NEXT: 2:2 into new: gain unpriceable model infeasible{{$}}
// UNPRICEABLE-NEXT: 2:2 regret -inf best -inf into new{{$}}
// UNPRICEABLE-NOT: opportunity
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
