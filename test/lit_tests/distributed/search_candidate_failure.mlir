// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-search-strategies="search-samples=20 search-seed=1 max-decision-extent=2" --verify-diagnostics %s -o /dev/null
// RUN: grep -v expected- %s | not enzymexlamlir-opt --verify-each --split-input-file --distributed-search-strategies="search-samples=20 search-seed=1 max-decision-extent=2" - -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOUD
// RUN: grep -v expected- %s | enzymexlamlir-opt --verify-each --mlir-print-op-on-diagnostic=false --split-input-file --distributed-search-strategies="search-samples=20 search-seed=1 max-decision-extent=2 fail-on-bad-candidate=false" - 2>&1 >/dev/null | FileCheck %s --check-prefix=OPTOUT

// How the search reports a candidate it can't price. By default the first
// candidate that fails ends the search: an error names the candidate and the
// part that can't be priced or planned, and is followed by one error saying the
// search fails outright. The first two runs leave op printing on; the second checks
// that the candidate error carries no attached op dump, which would otherwise
// print the whole module. The runs that strip the expected-* lines do so
// because enzymexlamlir-opt checks them even without -verify-diagnostics.
//
// With fail-on-bad-candidate=false the search instead scores such a candidate
// -infinity, finishes on one that is priced, and reports how many failed.
//
// Both inputs are clustered IR, one per kind of part that fails. The LNS
// strategy's own report of a start plan that can't be priced is covered by
// search_lns_guide.mlir's ODD_PRIME run.

// kernel_cant_be_priced: a kernel reversing a dimension that three logical
// axes of extent 2 partition, which the per-device lowering can't price when
// a mesh digit sits under a device-local factor (see
// search_kernel_rejection.mlir).

// expected-error@+2 {{can't be priced: }}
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

// OPTOUT: remark: distributed-search-strategies: {{[0-9]+}} of {{[0-9]+}} scored candidates failed (a part that can't be priced)
// OPTOUT-NOT: failing outright
// OPTOUT-NOT: no viable candidate

// LOUD: error: distributed-search-strategies: search candidate uid={{[0-9]+}}: kernel at {{.*}} can't be priced: {{.*}}position-dependent and holds a mesh digit
// LOUD: error: distributed-search-strategies: failing outright because fail-on-bad-candidate is set and search candidate uid={{[0-9]+}} failed; rerun with dump-candidates or --set-distributed-logging
// LOUD-NOT: see current operation

// -----

// collective_cant_be_planned: a reduction collective whose body is a subtract,
// which the per-device lowering can't carry, so a candidate that keeps the
// reduction split can't plan it.

// expected-error@+2 {{can't be planned: }}
// expected-error@+1 {{failing outright because fail-on-bad-candidate is set and search candidate uid=}}
module {
  %data_axis = distributed.LogicalMeshAxes 16 : <16>
  %data = axis.factor %data_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_data = axis.product (%data : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %model_axis = distributed.LogicalMeshAxes 8 : <8>
  %model = axis.factor %model_axis : !distributed.logical_mesh_axis<8><8, 1>
  %slot_model = axis.product (%model : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  %both = axis.product (%model : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>, %data : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %identity = axis.map %slot_model to %slot_model : [!axis.factor_group<8>] [!axis.factor_group<8>]
  "distributed.DistributedFunction"(%slot_data, %slot_model) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<16x8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<16x8xf32>):
    %zero = distributed.DistributedKernel () <[]>
      -> (tensor<f32>) <[<dim_partitioning_axes = [] : unreduced_axes = []>]>
      axes () {
      %cst = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0.000000e+00> : tensor<f32>
      distributed.DistributedYield (%cst : tensor<f32>)
    }
    %local = distributed.CastGlobalToLocal %arg0 axes (%slot_data : !axis.factor_group<16>, %slot_model : !axis.factor_group<8>) : tensor<16x8xf32> -> tensor<1x1xf32>
    %partial = distributed.DistributedKernel (%local : tensor<1x1xf32>, %zero : tensor<f32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
      axes (%slot_data : !axis.factor_group<16>, %slot_model : !axis.factor_group<8>) {
    ^bb0(%arg1: tensor<16x8xf32>, %arg2: tensor<f32>):
      %r = stablehlo.reduce(%arg1 init: %arg2) across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>} : (tensor<16x8xf32>, tensor<f32>) -> tensor<8xf32>
       reducer(%a: tensor<f32>, %b: tensor<f32>)  {
        %d = stablehlo.subtract %a, %b : tensor<f32>
        stablehlo.return %d : tensor<f32>
      }
      distributed.DistributedYield (%r : tensor<8xf32>)
    }
    %reduced = distributed.Collective %partial : tensor<1xf32> on %both : <128> to tensor<1xf32> on %slot_model : <8> reduces (%slot_data : !axis.factor_group<16>) maps %identity : !axis.map {
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %d = stablehlo.subtract %lhs, %rhs : tensor<f32>
      stablehlo.return %d : tensor<f32>
    }
    %awaited = distributed.Await %reduced : <tensor<1xf32>> -> tensor<1xf32>
    %global = distributed.CastLocalToGlobal %awaited axes (%slot_model : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    distributed.DistributedYield (%global : tensor<8xf32>)
  }) : (!axis.factor_group<16>, !axis.factor_group<8>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.000000e+06 : f64, device_mem_bandwidth = 1.000000e+09 : f64}
}

// OPTOUT: remark: distributed-search-strategies: {{[0-9]+}} of {{[0-9]+}} scored candidates failed (a part that can't be priced)
// OPTOUT-NOT: failing outright
// OPTOUT-NOT: no viable candidate

// LOUD: error: distributed-search-strategies: search candidate uid={{[0-9]+}}: collective at {{.*}} can't be planned: {{.*}}isn't a known associative reduction
// LOUD: error: distributed-search-strategies: failing outright because fail-on-bad-candidate is set and search candidate uid={{[0-9]+}} failed; rerun with dump-candidates or --set-distributed-logging
// LOUD-NOT: see current operation
