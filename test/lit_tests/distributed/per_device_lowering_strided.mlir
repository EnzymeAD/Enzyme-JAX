// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a kernel whose tensors hold a mesh
// digit. In a strided layout a device-local factor lists major to a physical
// one, so a device's elements are not one contiguous block of the dimension.
// - An op whose tiles Shardy lowers correctly at that layout is left to Shardy.
// - A reshape, constant or iota that holds a mesh digit, strided or contiguous,
//   and the other ops with a registered base case when strided, are lowered by
//   their base case from the layouts they declare, as a manual computation that
//   Shardy inlines among the ops it lowers.
//
// The inputs are what refine-partitioning-slots leaves: every slot is purely
// physical or purely device-local, and kernel operands are divided by every
// factor, device-local ones included.

// A tanh on a strided dimension: Shardy lowers it to the device's 8 elements.
// CHECK-LABEL: module @elementwise_strided
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8xf32>)
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK: ^bb0(%{{.*}}: tensor<8xf32>):
// CHECK: stablehlo.tanh %{{.*}} {{.*}} : tensor<8xf32>
// CHECK-NOT: distributed.ManualComputation
module @elementwise_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_all : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.tanh %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%n : tensor<32xf32>)
  }
}

// -----

// A dot_general contracting a strided dimension that both operands list alike.
// CHECK-LABEL: module @dot_general_strided_contraction
// CHECK: ^bb0(%{{.*}}: tensor<1x2xf32>, %{{.*}}: tensor<2x2xf32>):
// CHECK: stablehlo.dot_general %{{.*}}, %{{.*}}, contracting_dims = [1] x [0] {{.*}} : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<1x2xf32>
// CHECK-NOT: distributed.ManualComputation
module @dot_general_strided_contraction {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
  %p0:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>
  %fm = axis.factor %p0#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %fk = axis.factor %p0#1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %lk = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_m = axis.product (%fm : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %slot_l = axis.product (%lk : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_k = axis.product (%fk : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %group_m = axis.product (%fm : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %group_k = axis.product (%lk : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %fk : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_lhs = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%group_m : !axis.factor_group<2>, %group_k : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<8x2xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%group_k : !axis.factor_group<8>, %none : !axis.factor_group<1>) : tensor<8x2xf32> -> tensor<1x2xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<1x1xf32>, %rhs : tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1, 2], []] : unreduced_axes = []>]>
    -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%slot_m : !axis.factor_group<2>, %slot_l : !axis.factor_group<2>, %slot_k : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<2x8xf32>, %arg1: tensor<8x2xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[1, 2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<2x8xf32>, tensor<8x2xf32>) -> tensor<2x2xf32>
    distributed.DistributedYield (%d : tensor<2x2xf32>)
  }
}

// -----

// A sum over a strided dimension: each device reduces its own 8 elements.
// CHECK-LABEL: module @reduce_strided
// CHECK: stablehlo.reduce(%{{.*}} init: %{{.*}}) applies stablehlo.add across dimensions = [1] {{.*}} : (tensor<2x8xf32>, tensor<f32>) -> tensor<2xf32>
// CHECK-NOT: distributed.ManualComputation
module @reduce_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<2x32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%none : !axis.factor_group<1>, %group_all : !axis.factor_group<8>) : tensor<2x32xf32> -> tensor<2x4xf32>
  %init = stablehlo.constant dense<0.0> : tensor<f32>
  %r = distributed.DistributedKernel (%in : tensor<2x4xf32>, %init : tensor<f32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x32xf32>, %arg1: tensor<f32>):
    %s = stablehlo.reduce(%arg0 init: %arg1) applies stablehlo.add across dimensions = [1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} : (tensor<2x32xf32>, tensor<f32>) -> tensor<2xf32>
    distributed.DistributedYield (%s : tensor<2xf32>)
  }
}

// -----

// A broadcast_in_dim of a strided vector into a new major dimension.
// CHECK-LABEL: module @broadcast_in_dim_strided
// CHECK: stablehlo.broadcast_in_dim %{{.*}}, dims = [1] {{.*}} : (tensor<8xf32>) -> tensor<4x8xf32>
// CHECK-NOT: distributed.ManualComputation
module @broadcast_in_dim_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_all : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %b = stablehlo.broadcast_in_dim %arg0, dims = [1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<4x32xf32>
    distributed.DistributedYield (%b : tensor<4x32xf32>)
  }
}

// -----

// A transpose that moves a strided dimension from minor to major.
// CHECK-LABEL: module @transpose_strided
// CHECK: stablehlo.transpose %{{.*}}, dims = [1, 0] {{.*}} : (tensor<2x8xf32>) -> tensor<8x2xf32>
// CHECK-NOT: distributed.ManualComputation
module @transpose_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %none = axis.product ()
  %g_in = stablehlo.constant dense<1.0> : tensor<2x32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%none : !axis.factor_group<1>, %group_all : !axis.factor_group<8>) : tensor<2x32xf32> -> tensor<2x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<4x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x32xf32>):
    %t = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2], []] : unreduced_axes = []>]>} : (tensor<2x32xf32>) -> tensor<32x2xf32>
    distributed.DistributedYield (%t : tensor<32x2xf32>)
  }
}

// -----

// A reshape splitting a strided dimension onto separate dimensions.
// CHECK-LABEL: module @reshape_split_strided
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<4xf32>)
// CHECK-NEXT: -> (tensor<2x2x1xf32>)
// CHECK: stablehlo.reshape %{{.*}} : (tensor<4xf32>) -> tensor<2x2x1xf32>
// CHECK-NOT: distributed.ManualComputation
module @reshape_split_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %local_axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_a = axis.factor %local_axis_a : !distributed.device_local_axis<2> <2, 1>
  %local_axis_b = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_b = axis.factor %local_axis_b : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%local_a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_b = axis.product (%local_b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %group_all = axis.product (%local_a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %local_b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_all : !axis.factor_group<32>) : tensor<32xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32xf32>):
    %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<2x2x8xf32>
    distributed.DistributedYield (%r0 : tensor<2x2x8xf32>)
  }
}

// -----

// A tanh feeding a split reshape: the reshape takes the device's 4 elements.
// CHECK-LABEL: module @reshape_after_elementwise_strided
// CHECK: %[[TANH:.*]] = stablehlo.tanh %{{.*}} {{.*}} : tensor<4xf32>
// CHECK: stablehlo.reshape %[[TANH]] : (tensor<4xf32>) -> tensor<2x2x1xf32>
// CHECK-NOT: distributed.ManualComputation
module @reshape_after_elementwise_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %local_axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_a = axis.factor %local_axis_a : !distributed.device_local_axis<2> <2, 1>
  %local_axis_b = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_b = axis.factor %local_axis_b : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%local_a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_b = axis.product (%local_b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %group_all = axis.product (%local_a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %local_b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_all : !axis.factor_group<32>) : tensor<32xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.tanh %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    %r0 = stablehlo.reshape %n {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<2x2x8xf32>
    distributed.DistributedYield (%r0 : tensor<2x2x8xf32>)
  }
}

// -----

// A reshape merging per-dimension strided factors into one dimension.
// CHECK-LABEL: module @reshape_merge_strided
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2x2x1xf32>)
// CHECK-NEXT: -> (tensor<4xf32>)
// CHECK: stablehlo.reshape %{{.*}} : (tensor<2x2x1xf32>) -> tensor<4xf32>
// CHECK-NOT: distributed.ManualComputation
module @reshape_merge_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %local_axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_a = axis.factor %local_axis_a : !distributed.device_local_axis<2> <2, 1>
  %local_axis_b = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local_b = axis.factor %local_axis_b : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%local_a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_b = axis.product (%local_b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<2x2x8xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) : tensor<2x2x8xf32> -> tensor<1x1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<2x2x8xf32>):
    %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : (tensor<2x2x8xf32>) -> tensor<32xf32>
    distributed.DistributedYield (%r0 : tensor<32xf32>)
  }
}

// -----

// A cast and anchor with a strided layout inside the function body.
// CHECK-LABEL: module @interior_anchor_strided
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<8xf32> -> tensor<4xf32>
// CHECK: distributed.AnchorPartitioning %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<4xf32>
// CHECK: distributed.CastLocalToGlobal %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<4xf32> -> tensor<8xf32>
module @interior_anchor_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %local = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
  %anchored = distributed.AnchorPartitioning %local axes (%group : !axis.factor_group<4>) : tensor<2xf32>
  %out = distributed.CastLocalToGlobal %anchored axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}

// -----

// A call with a strided argument layout: its result is retyped to 4 elements.
// CHECK-LABEL: module @interior_call_strided
// CHECK: distributed.DistributedCall @callee (%{{.*}} : tensor<4xf32>)
// CHECK-NEXT: -> (tensor<4xf32>)
module @interior_call_strided {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "callee"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
  "distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, function_type = () -> (), output_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, sym_name = "main"}> ({
    %global = stablehlo.constant dense<1.0> : tensor<8xf32>
    %local = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %result = distributed.DistributedCall @callee (%local : tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>)
    distributed.DistributedYield ()
  }) : () -> ()
}

// -----

// An fft next to an elementwise op: the fft is lowered by the dft base case.
// CHECK-LABEL: module @dft_in_mixed_kernel
// CHECK: ^bb0(%{{.*}}: tensor<1x8xcomplex<f32>>):
// CHECK: %[[FFT:.*]] = stablehlo.fft %{{.*}}, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
// CHECK: %[[BACK:.*]] = stablehlo.reshape %[[FFT]] : (tensor<8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: stablehlo.negate %[[BACK]] {{.*}} : tensor<1x8xcomplex<f32>>
// CHECK-NOT: distributed.ManualComputation
module @dft_in_mixed_kernel {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %batch = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x8xcomplex<f32>>
  %in = distributed.CastGlobalToLocal %global axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<2x8xcomplex<f32>> -> tensor<1x8xcomplex<f32>>
  %r = distributed.DistributedKernel (%in : tensor<1x8xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x8xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x8xcomplex<f32>>):
    %t = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    %n = stablehlo.negate %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%n : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A dense literal strided by a device-local factor is sliced per digit.
// CHECK-LABEL: module @constant_strided
// CHECK: stablehlo.partition_id
// CHECK: %[[COORD:.*]] = stablehlo.remainder %{{.*}}, %{{.*}} : tensor<i64>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: stablehlo.constant dense<[1.000000e+00, 2.000000e+00, 3.000000e+00,
// CHECK: %[[VIEW:.*]] = stablehlo.reshape %{{.*}} : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK: %[[TILE:.*]] = stablehlo.dynamic_slice %[[VIEW]], %[[ZERO]], %[[COORD]], sizes = [2, 1] :
// CHECK: stablehlo.reshape %[[TILE]] : (tensor<2x1xf32>) -> tensor<2xf32>
// CHECK-NOT: distributed.ManualComputation
module @constant_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_local : !axis.factor_group<2>, %slot_held : !axis.factor_group<4>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

// A dense literal held on a contiguous layout is sliced by its base case.
// CHECK-LABEL: module @constant_contiguous_held
// CHECK: stablehlo.partition_id
// CHECK: %[[COORD:.*]] = stablehlo.remainder %{{.*}}, %{{.*}} : tensor<i64>
// CHECK: %[[ZERO:.*]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK: %[[VIEW:.*]] = stablehlo.reshape %{{.*}} : (tensor<8xf32>) -> tensor<4x2xf32>
// CHECK: %[[TILE:.*]] = stablehlo.dynamic_slice %[[VIEW]], %[[COORD]], %[[ZERO]], sizes = [1, 2] :
// CHECK: stablehlo.reshape %[[TILE]] : (tensor<1x2xf32>) -> tensor<2xf32>
// CHECK-NOT: distributed.ManualComputation
module @constant_contiguous_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<4>, %slot_local : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

// A strided iota along its own dimension is built from its digits.
// CHECK-LABEL: module @iota_held_dimension
// CHECK: stablehlo.partition_id
// CHECK: %[[COORD:.*]] = stablehlo.remainder %{{.*}}, %{{.*}} : tensor<i64>
// CHECK: %[[WEIGHT:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[SCALED:.*]] = stablehlo.multiply %[[COORD]], %[[WEIGHT]] : tensor<i64>
// CHECK: stablehlo.add %{{.*}}, %[[SCALED]] : tensor<i64>
// CHECK: stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK: %[[WEIGHT_A:.*]] = stablehlo.constant dense<8> : tensor<4xi64>
// CHECK: %[[PART_A:.*]] = stablehlo.multiply %{{.*}}, %[[WEIGHT_A]] : tensor<4xi64>
// CHECK: %[[SUM_A:.*]] = stablehlo.add %{{.*}}, %[[PART_A]] : tensor<4xi64>
// CHECK: stablehlo.remainder %{{.*}}, %{{.*}} : tensor<4xi64>
// CHECK: %[[WEIGHT_B:.*]] = stablehlo.constant dense<1> : tensor<4xi64>
// CHECK: %[[PART_B:.*]] = stablehlo.multiply %{{.*}}, %[[WEIGHT_B]] : tensor<4xi64>
// CHECK: %[[SUM:.*]] = stablehlo.add %[[SUM_A]], %[[PART_B]] : tensor<4xi64>
// CHECK: stablehlo.convert %[[SUM]] : (tensor<4xi64>) -> tensor<4xf32>
// CHECK-NOT: distributed.ManualComputation
module @iota_held_dimension {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2a = axis.factor %axis_a : !distributed.device_local_axis<2> <2, 1>
  %axis_b = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2b = axis.factor %axis_b : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%l2a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_b = axis.product (%l2b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_held : !axis.factor_group<4>, %slot_b : !axis.factor_group<2>) {
    %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<16xf32>
    distributed.DistributedYield (%c : tensor<16xf32>)
  }
}

// -----

// An iota strided only along another dimension is left to Shardy.
// CHECK-LABEL: module @negative_iota_strided_other_dimension
// CHECK-NOT: stablehlo.partition_id
// CHECK: stablehlo.iota dim = 0 : tensor<4x2xf32>
// CHECK-NOT: stablehlo.convert
module @negative_iota_strided_other_dimension {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2a = axis.factor %axis_a : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%l2a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_held : !axis.factor_group<4>) {
    %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0, 1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
    distributed.DistributedYield (%c : tensor<4x8xf32>)
  }
}

// -----

// An iota held contiguously along its own dimension is built from its digits.
// CHECK-LABEL: module @iota_contiguous_held_dimension
// CHECK: stablehlo.partition_id
// CHECK: %[[COORD:.*]] = stablehlo.remainder %{{.*}}, %{{.*}} : tensor<i64>
// CHECK: %[[STRIDE:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: stablehlo.multiply %[[COORD]], %[[STRIDE]] : tensor<i64>
// CHECK: stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK-NOT: stablehlo.dynamic_slice
module @iota_contiguous_held_dimension {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2a = axis.factor %axis_a : !distributed.device_local_axis<2> <2, 1>
  %slot_a = axis.product (%l2a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<4>, %slot_a : !axis.factor_group<2>) {
    %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

// A reshape splitting a contiguous held dimension is a local reshape.
// CHECK-LABEL: module @reshape_split_contiguous_held
// CHECK: ^bb0(%[[ARG:.*]]: tensor<4xf32>):
// CHECK: stablehlo.reshape %[[ARG]] {{.*}}: (tensor<4xf32>) -> tensor<1x4xf32>
// CHECK-NOT: distributed.ManualComputation
module @reshape_split_contiguous_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %group_in = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<16xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_in : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<4>, %slot_local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<16xf32>):
    %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<4x4xf32>
    distributed.DistributedYield (%r0 : tensor<4x4xf32>)
  }
}

// -----

// The same reshape nested in a region is admitted and left to Shardy.
// CHECK-LABEL: module @reshape_split_contiguous_held_nested
// CHECK: ^bb0(%[[ARG:.*]]: tensor<4xf32>):
// CHECK-NOT: stablehlo.partition_id
// CHECK: stablehlo.while
// CHECK: stablehlo.reshape %[[ARG]] {{.*}}: (tensor<4xf32>) -> tensor<1x4xf32>
module @reshape_split_contiguous_held_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %group_in = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<16xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%group_in : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<4>, %slot_local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<16xf32>):
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<4x4xf32>
      %n = stablehlo.negate %r0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x4xf32>
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A base-case reshape carries a dot's partial result through to a negate and out of the kernel unreduced.
// CHECK-LABEL: module @reshape_carries_unreduced_axes
// CHECK: distributed.DistributedKernel
// CHECK-NEXT: -> (tensor<1x2x2xf32>) {{.*}}unreduced_axes = [1]
// CHECK: %[[DOT:.*]] = stablehlo.dot_general {{.*}} -> tensor<1x4xf32>
// CHECK-NOT: stablehlo.all_reduce
// CHECK: %[[RESHAPE:.*]] = stablehlo.reshape %[[DOT]] : (tensor<1x4xf32>) -> tensor<1x2x2xf32>
// CHECK-NOT: stablehlo.all_reduce
// CHECK: %[[NEGATE:.*]] = stablehlo.negate %[[RESHAPE]]
// CHECK-NOT: stablehlo.all_reduce
// CHECK: distributed.DistributedYield (%[[NEGATE]] : tensor<1x2x2xf32>)
module @reshape_carries_unreduced_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
  %p0:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>
  %fm = axis.factor %p0#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %fk = axis.factor %p0#1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot_m = axis.product (%fm : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %slot_k = axis.product (%fk : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %g_lhs = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %lhs = distributed.CastGlobalToLocal %g_lhs axes (%slot_m : !axis.factor_group<2>, %slot_k : !axis.factor_group<4>) : tensor<2x8xf32> -> tensor<1x2xf32>
  %g_rhs = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %rhs = distributed.CastGlobalToLocal %g_rhs axes (%slot_k : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %r = distributed.DistributedKernel (%lhs : tensor<1x2xf32>, %rhs : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<1x2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = [1]>]>
    axes (%slot_m : !axis.factor_group<2>, %slot_k : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<2x8xf32>, %arg1: tensor<8x4xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = [1]>]>} : (tensor<2x8xf32>, tensor<8x4xf32>) -> tensor<2x4xf32>
    %r0 = stablehlo.reshape %d {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = [1]>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = [1]>]>} : (tensor<2x4xf32>) -> tensor<2x2x2xf32>
    %n = stablehlo.negate %r0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = [1]>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [], []] : unreduced_axes = [1]>]>} : tensor<2x2x2xf32>
    distributed.DistributedYield (%n : tensor<2x2x2xf32>)
  }
}

// -----

// An iota held along its own dimension by axis 0 of a column-major mesh decodes its coordinate by id stride 1.
// CHECK-LABEL: module @iota_contiguous_held_column_major_mesh
// CHECK: %[[ID:.*]] = stablehlo.convert %{{.*}} : (tensor<ui32>) -> tensor<i64>
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %[[ID]], %[[ONE]] : tensor<i64>
// CHECK: %[[COORD:.*]] = stablehlo.remainder %[[QUOTIENT]], %[[TWO]] : tensor<i64>
// CHECK: %[[STRIDE:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK: stablehlo.multiply %[[COORD]], %[[STRIDE]] : tensor<i64>
// CHECK: stablehlo.iota dim = 0 : tensor<4xi64>
module @iota_contiguous_held_column_major_mesh {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>
  %f2 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<4>) {
    %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

// A dense literal held by axis 0 of a column-major mesh is sliced at the coordinate decoded by id stride 1.
// CHECK-LABEL: module @constant_contiguous_held_column_major_mesh
// CHECK: %[[ID:.*]] = stablehlo.convert %{{.*}} : (tensor<ui32>) -> tensor<i64>
// CHECK: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %[[ID]], %[[ONE]] : tensor<i64>
// CHECK: %[[COORD:.*]] = stablehlo.remainder %[[QUOTIENT]], %[[TWO]] : tensor<i64>
// CHECK: %[[VIEW:.*]] = stablehlo.reshape %{{.*}} : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK: stablehlo.dynamic_slice %[[VIEW]], %[[COORD]], %{{.*}}, sizes = [1, 4] :
module @constant_contiguous_held_column_major_mesh {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>
  %f2 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<4>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

// An entry's strided argument and result are re-laid out around their casts.
// CHECK-LABEL: module @entry_boundary_strided
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %{{.*}} : (tensor<16xf32>) -> tensor<2x2x2x2xf32>
// CHECK: %[[PHYSICAL:.*]] = stablehlo.transpose %[[SPLIT]], dims = [2, 0, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
// CHECK: %[[VIEW:.*]] = stablehlo.reshape %[[PHYSICAL]] : (tensor<2x2x2x2xf32>) -> tensor<16xf32>
// CHECK: %[[LOCAL:.*]] = distributed.CastGlobalToLocal %[[VIEW]] axes (%{{.*}} : !axis.factor_group<2>) : tensor<16xf32> -> tensor<8xf32>
// CHECK: %[[GLOBAL:.*]] = distributed.CastLocalToGlobal %[[LOCAL]] axes (%{{.*}} : !axis.factor_group<2>) : tensor<8xf32> -> tensor<16xf32>
// CHECK: %[[RESPLIT:.*]] = stablehlo.reshape %[[GLOBAL]] : (tensor<16xf32>) -> tensor<2x2x2x2xf32>
// CHECK: %[[DECLARED:.*]] = stablehlo.transpose %[[RESPLIT]], dims = [1, 2, 0, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
// CHECK: %[[RESULT:.*]] = stablehlo.reshape %[[DECLARED]] : (tensor<2x2x2x2xf32>) -> tensor<16xf32>
// CHECK: distributed.DistributedYield (%[[RESULT]] : tensor<16xf32>)
module @entry_boundary_strided {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis_a = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2a = axis.factor %local_axis_a : !distributed.device_local_axis<2> <2, 1>
  %local_axis_b = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2b = axis.factor %local_axis_b : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2a : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %l2b : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<16xf32>) -> tensor<16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<16xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<8>) : tensor<16xf32> -> tensor<2xf32>
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<8>) : tensor<2xf32> -> tensor<16xf32>
    distributed.DistributedYield (%global : tensor<16xf32>)
  }) : (!axis.factor_group<8>) -> ()
}

// -----

// A strided cast in a function the program calls gets no view change.
// CHECK-LABEL: module @callee_boundary_strided
// CHECK-NOT: stablehlo.{{reshape|transpose}}
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<8xf32> -> tensor<4xf32>
// CHECK: distributed.CastLocalToGlobal
// CHECK-NOT: stablehlo.{{reshape|transpose}}
module @callee_boundary_strided {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "callee"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    distributed.DistributedYield (%global : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// A strided entry cast of a computed value is re-laid out in its prologue.
// CHECK-LABEL: module @entry_prologue_strided
// CHECK: %[[VIEW:.*]] = stablehlo.reshape %{{.*}} : (tensor<8xf32>) -> tensor<2x4xf32>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[VIEW]] : (tensor<2x4xf32>) -> tensor<2x2x2x1xf32>
// CHECK: %[[PHYSICAL:.*]] = stablehlo.transpose %[[SPLIT]], dims = [0, 2, 1, 3] : (tensor<2x2x2x1xf32>) -> tensor<2x2x2x1xf32>
// CHECK: %[[MAJOR:.*]] = stablehlo.reshape %[[PHYSICAL]] : (tensor<2x2x2x1xf32>) -> tensor<2x4xf32>
// CHECK: distributed.CastGlobalToLocal %[[MAJOR]] axes (%{{.*}} : !axis.factor_group<1>, %{{.*}} : !axis.factor_group<2>) : tensor<2x4xf32> -> tensor<2x2xf32>
module @entry_prologue_strided {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<2x4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %view = stablehlo.reshape %arg0 : (tensor<8xf32>) -> tensor<2x4xf32>
    %local = distributed.CastGlobalToLocal %view axes (%none : !axis.factor_group<1>, %group : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<2x1xf32>
    %global = distributed.CastLocalToGlobal %local axes (%none : !axis.factor_group<1>, %group : !axis.factor_group<4>) : tensor<2x1xf32> -> tensor<2x4xf32>
    distributed.DistributedYield (%global : tensor<2x4xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// A strided exit cast whose result reaches the return through a reshape.
// CHECK-LABEL: module @entry_epilogue_strided
// CHECK: %[[GLOBAL:.*]] = distributed.CastLocalToGlobal %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<4xf32> -> tensor<8xf32>
// CHECK: %[[SPLIT:.*]] = stablehlo.reshape %[[GLOBAL]] : (tensor<8xf32>) -> tensor<2x2x2xf32>
// CHECK: %[[DECLARED:.*]] = stablehlo.transpose %[[SPLIT]], dims = [1, 0, 2] : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
// CHECK: %[[RESTORED:.*]] = stablehlo.reshape %[[DECLARED]] : (tensor<2x2x2xf32>) -> tensor<8xf32>
// CHECK: stablehlo.reshape %[[RESTORED]] : (tensor<8xf32>) -> tensor<2x4xf32>
module @entry_epilogue_strided {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<2x4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    %view = stablehlo.reshape %global : (tensor<8xf32>) -> tensor<2x4xf32>
    distributed.DistributedYield (%view : tensor<2x4xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// An optimization barrier in a strided kernel, over one strided and one
// contiguous value: it has no sharding rule, but it passes each value through,
// so Shardy lowers it to one barrier over the device's tiles.
// CHECK-LABEL: module @optimization_barrier_strided
// CHECK: ^bb0(%[[STRIDED:.*]]: tensor<8xf32>, %[[CONTIGUOUS:.*]]: tensor<2x4xf32>):
// CHECK: stablehlo.optimization_barrier {{.*}}%[[STRIDED]], %[[CONTIGUOUS]] : tensor<8xf32>, tensor<2x4xf32>
// CHECK-NOT: distributed.ManualComputation
module @optimization_barrier_strided {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %high = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %low = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_high = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %slot_low = axis.product (%low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_all = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %group_physical = axis.product (%high : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %low : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %g_strided = stablehlo.constant dense<1.0> : tensor<32xf32>
  %strided = distributed.CastGlobalToLocal %g_strided axes (%group_all : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
  %none = axis.product ()
  %g_contiguous = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %contiguous = distributed.CastGlobalToLocal %g_contiguous axes (%group_physical : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %r:2 = distributed.DistributedKernel (%strided : tensor<4xf32>, %contiguous : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 2], []] : unreduced_axes = []>]>
    -> (tensor<4xf32>, tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 2], []] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>, %arg1: tensor<8x4xf32>):
    %b:2 = "stablehlo.optimization_barrier"(%arg0, %arg1) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 2], []] : unreduced_axes = []>]>} : (tensor<32xf32>, tensor<8x4xf32>) -> (tensor<32xf32>, tensor<8x4xf32>)
    distributed.DistributedYield (%b#0 : tensor<32xf32>, %b#1 : tensor<8x4xf32>)
  }
}
