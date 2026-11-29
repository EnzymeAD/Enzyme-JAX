// RUN: enzymexlamlir-opt %s --canonicalize --distributed-search-lowering-pipeline --distributed-to-stablehlo | FileCheck %s

// An entry argument with a strided layout is read by one cast directly and by
// another through an AnchorPartitioning of the same axes (the shape left by
// folding a cast round trip). Canonicalization must merge the casts so
// per-device lowering accepts the strided layout and export hoists a single
// view change for the argument. The RUN line has no CSE between
// canonicalization and lowering, matching the search pipeline.
//
// The argument is re-laid out once and both kernels read that one shard.
// CHECK-LABEL: func.func @main(
// CHECK-SAME: %[[ARG:[^:]*]]: tensor<8xf32>
// CHECK: stablehlo.reshape %[[ARG]]
// CHECK: stablehlo.transpose
// CHECK: call @main_per_device(%{{[^,]*}}) :
// CHECK-LABEL: func.func private @main_per_device(
// CHECK-SAME: %[[SHARD:[^:]*]]: tensor<4xf32>) ->
// CHECK-DAG: stablehlo.tanh %[[SHARD]]
// CHECK-DAG: stablehlo.exponential %[[SHARD]]

module @strided_entry_argument_anchored_cast {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %tanh = distributed.DistributedKernel (%local : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>) {
    ^bb0(%in: tensor<8xf32>):
      %n = stablehlo.tanh %in {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
      distributed.DistributedYield (%n : tensor<8xf32>)
    }
    %anchored = distributed.AnchorPartitioning %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32>
    %again = distributed.CastGlobalToLocal %anchored axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %exp = distributed.DistributedKernel (%again : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>) {
    ^bb0(%in: tensor<8xf32>):
      %n = stablehlo.exponential %in {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
      distributed.DistributedYield (%n : tensor<8xf32>)
    }
    %global = distributed.CastLocalToGlobal %tanh axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    %global2 = distributed.CastLocalToGlobal %exp axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    distributed.DistributedYield (%global : tensor<8xf32>, %global2 : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}
