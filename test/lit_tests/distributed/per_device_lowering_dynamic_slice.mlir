// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a dynamic_slice that holds a mesh
// digit through its base case, which slices the device's tile with the local
// slice sizes.

// A held full-extent dimension: each device slices its whole tile along it.
// CHECK-LABEL: module @dynamic_slice_full_extent_held
// CHECK: ^bb0(%[[ARG:.*]]: tensor<4x4xf32>):
// CHECK: %[[I:.*]] = stablehlo.constant {{.*}}dense<1> : tensor<i32>
// CHECK: %[[Z:.*]] = stablehlo.constant {{.*}}dense<0> : tensor<i32>
// CHECK: stablehlo.dynamic_slice %[[ARG]], %[[I]], %[[Z]], sizes = [1, 4] : (tensor<4x4xf32>, tensor<i32>, tensor<i32>) -> tensor<1x4xf32>
module @dynamic_slice_full_extent_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<4x8xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [1, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    distributed.DistributedYield (%s : tensor<1x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<1x4xf32> -> tensor<1x8xf32>
}

// -----

// A full-extent dimension that neither side holds, split into different
// device-local digits on the operand and the result: both tiles keep the whole
// dimension, so the slice is admitted.
// CHECK-LABEL: module @dynamic_slice_full_extent_split_unheld
// CHECK: ^bb0(%[[ARG:.*]]: tensor<2x8xf32>):
// CHECK: stablehlo.dynamic_slice %[[ARG]], %{{.*}}, %{{.*}}, sizes = [2, 8] : (tensor<2x8xf32>, tensor<i32>, tensor<i32>) -> tensor<2x8xf32>
module @dynamic_slice_full_extent_split_unheld {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %la = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %la4 = axis.factor %la : !distributed.device_local_axis<4> <4, 1>
  %k4 = axis.product (%la4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%split : !axis.factor_group<2>, %k4 : !axis.factor_group<4>) : tensor<4x8xf32> -> tensor<2x2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<2x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>, %k4 : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<4x8xf32>
    distributed.DistributedYield (%s : tensor<4x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<2x8xf32> -> tensor<4x8xf32>
}
