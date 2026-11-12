// RUN: enzymexlamlir-opt --verify-each --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 max-decision-extent=2" --verify-diagnostics %s -o /dev/null
// RUN: grep -v expected- %s | enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="search-strategy=mcts search-samples=20 search-seed=1 max-decision-extent=2 fail-on-bad-candidate=false" 2>&1 >/dev/null | FileCheck %s --check-prefix=OPTOUT

// A kernel the per-device lowering rejects makes its candidate fail, and the
// error names the kernel and the reason. The kernel reverses a dimension that
// three logical axes of extent 2 partition; the reverse has no sharding rule
// attribute, so the lowering treats the dimension as position-dependent, which
// it can't lower when the dimension holds a mesh digit under a device-local
// factor. A candidate that binds the first and last axes to the two digits of
// the physical axis and the middle one to a device-local factor
// ([d0:2][L2][d1:2]) is such a candidate; the ones that keep every axis
// device-local, or put the digits on the major side, lower and are priced.
//
// By default the first rejected candidate ends the search, with an error
// naming it followed by one saying the search fails outright.
// expected-error-re@+2 {{search candidate uid={{[0-9]+}}: kernel at {{.*}} can't be priced: {{.*}}this operator's dimension 0 is position-dependent and holds a mesh digit}}
// expected-error@+1 {{failing outright because fail-on-bad-candidate is set and search candidate uid=}}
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

// With fail-on-bad-candidate=false the rejected candidates score -infinity,
// the search finishes on one that is priced, and the count of failures is
// reported once.
// OPTOUT: remark: distributed-search-strategies: {{[0-9]+}} of {{[0-9]+}} scored candidates failed
// OPTOUT-NOT: failing outright
// OPTOUT-NOT: no viable candidate
