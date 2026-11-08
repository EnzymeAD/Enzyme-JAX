// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --materialize-distributed-collectives %s | FileCheck %s

// A distributed function whose frozen argument shardings put two arguments on
// distinct device-local axes seeds one local class (the sort's dimension) with
// two anchors, which materialization accepts.
// CHECK-LABEL: module @frozen_device_local_axes
// CHECK: "distributed.DistributedFunction"
// CHECK: stablehlo.sort
module @frozen_device_local_axes {
  %axis_a = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %axis_b = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %factor_a = axis.factor %axis_a : !distributed.device_local_axis<4><4, 1>
  %factor_b = axis.factor %axis_b : !distributed.device_local_axis<8><4, 2>
  %group_a = axis.product (%factor_a : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %group_b = axis.product (%factor_b : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 2>)
  "distributed.DistributedFunction"(%group_a, %group_b) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>):
    %sorted:2 = "stablehlo.sort"(%arg0, %arg1) <{dimension = 0 : i64}> ({
    ^bb0(%x: tensor<f32>, %y: tensor<f32>, %z: tensor<f32>, %w: tensor<f32>):
      %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %less : tensor<i1>
    }) : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    distributed.DistributedYield (%sorted#0 : tensor<4xf32>, %sorted#1 : tensor<4xf32>)
  }) : (!axis.factor_group<4>, !axis.factor_group<4>) -> ()
}
