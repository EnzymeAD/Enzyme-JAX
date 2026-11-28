// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-plan-digits="schedule=true" %s -o /dev/null

// A top-level op with a region other than a kernel, a call or a collective has
// no section kind, so the schedule report refuses it rather than treat its
// work as glue.
module @no_section_kind_for_region {
  %0 = axis.product (%1 : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %1 = axis.factor %2 : !distributed.logical_mesh_axis<2><2, 1>
  %2 = distributed.LogicalMeshAxes 2 : <2>
  "distributed.DistributedFunction"(%0) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<2xf32>) -> tensor<2xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2xf32>):
    // expected-error @below {{the section schedule has no section kind for a top-level op with a region}}
    %3 = "stablehlo.while"(%arg0) ({
    ^bb0(%arg1: tensor<2xf32>):
      %condition = stablehlo.constant dense<false> : tensor<i1>
      stablehlo.return %condition : tensor<i1>
    }, {
    ^bb0(%arg1: tensor<2xf32>):
      stablehlo.return %arg1 : tensor<2xf32>
    }) : (tensor<2xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%3 : tensor<2xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// negative_function_without_body: a function with an empty body has no
// sections, so the report skips it; only the mesh digits are reported.
module @negative_function_without_body {
  "distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, function_type = () -> (), output_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, sym_name = "f"}> ({
  }) : () -> ()
  // expected-remark @below {{mesh digits}}
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>]
}
