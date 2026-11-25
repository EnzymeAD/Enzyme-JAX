// A plan the lowering rejects is a bad candidate. The kernel reverses a
// dimension that two conflicting logical axes of extent 2 partition, on a
// 2-device mesh, so three plans are legal: nothing sharded, the major axis on
// the mesh digit, and the minor one. The reverse has no sharding rule, so the
// lowering treats the dimension as position-dependent and rejects the last
// plan, whose mesh digit sits under a device-local factor (as in
// search_kernel_rejection.mlir). Each move meets that plan with probability at
// least 1/4, so 100 moves miss it with probability below 1e-12.

// By default the bad candidate fails the search, naming it.
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns search-moves=100" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BAD_CANDIDATE
// BAD_CANDIDATE: error: distributed-search-strategies: lns candidate {{[0-9]+}} (plan [2:{1}]) can't be priced: kernel at {{.*}} can't be priced: {{.*}}position-dependent and holds a mesh digit
// BAD_CANDIDATE: error: distributed-search-strategies: failing outright because fail-on-bad-candidate is set and lns candidate {{[0-9]+}} failed; rerun with --set-distributed-logging=root=<dir> to get its parts

// Under a logging root the error names the bad candidate's log directory,
// written before the search fails, whose parts.json holds the rejection.
// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: not enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --set-distributed-logging="root=%t.dir module-name=badmod" --distributed-search-strategies="strategy=lns search-moves=100" %s -o /dev/null 2> %t.logged.stderr
// RUN: FileCheck %s --check-prefix=BAD_CANDIDATE_LOGGED < %t.logged.stderr
// RUN: cat $(sed -n 's/.*its log is in \(.*\)$/\1/p' %t.logged.stderr)/parts.json | FileCheck %s --check-prefix=BAD_CANDIDATE_PARTS
// BAD_CANDIDATE_LOGGED: lns candidate {{[0-9]+}} failed; its log is in {{.*}}/badmod-{{[^/]*}}/Candidates/{{[0-9]+$}}
// BAD_CANDIDATE_PARTS: "rejected":"{{.*}}position-dependent and holds a mesh digit

// With fail-on-bad-candidate=false the bad candidate is infeasible, counted as
// failed, and the search answers a plan that is priced: main reads no logical
// axis once it is applied.
// RUN: enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --distributed-search-strategies="strategy=lns search-moves=100 fail-on-bad-candidate=false log-progress=true" %s -o %t.optout 2> %t.optout.stderr
// RUN: FileCheck %s --check-prefix=BAD_CANDIDATE_OPTOUT < %t.optout.stderr
// RUN: test $(sed -n 's/.* lns: .*, \([0-9]*\) failed,.*/\1/p' %t.optout.stderr) -gt 0
// RUN: FileCheck %s --check-prefix=BAD_CANDIDATE_OPTOUT_IR < %t.optout
// BAD_CANDIDATE_OPTOUT: distributed-search-strategies: lns: {{[0-9]+}} rollouts,
// BAD_CANDIDATE_OPTOUT-NOT: error
// BAD_CANDIDATE_OPTOUT_IR: "distributed.DistributedFunction"
// BAD_CANDIDATE_OPTOUT_IR-NOT: logical_mesh_axis

module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %all = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>, %b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a, %slot_b) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> tensor<4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %6 = distributed.CastGlobalToLocal %arg0 axes (%all : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %7 = distributed.DistributedKernel (%6 : tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<4xf32>):
      %9 = stablehlo.reverse %arg1, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<4xf32>
      distributed.DistributedYield (%9 : tensor<4xf32>)
    }
    %8 = distributed.CastLocalToGlobal %7 axes (%all : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%8 : tensor<4xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
