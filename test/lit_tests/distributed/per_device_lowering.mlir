// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering retypes every local value to one device's
// tensor, which divides each dimension by its physical factors only: a
// device-local factor stays inside the device's tensor. Casts keep their
// physical factors, kernels are lowered from the sharding they declare and
// end with empty partitioning axes, and edge collectives are rebuilt from the
// layouts of the anchors around them.
//
// The inputs are what refine-partitioning-slots leaves: every slot is purely
// physical or purely device-local, and local types divide by every factor,
// device-local ones included.

// A kernel over one physical axis of 4 on a dimension of 8: Shardy lowers the
// body to one device's 2 elements, and the slot is left empty.
// CHECK-LABEL: module @kernel_single_axis
// CHECK: %[[EMPTY:.*]] = axis.product ()
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2xf32>)
// CHECK-NEXT: -> (tensor<2xf32>)
// CHECK-NEXT: axes (%[[EMPTY]] : !axis.factor_group<1>) {
// CHECK-NEXT: ^bb0(%{{.*}}: tensor<2xf32>):
// CHECK: stablehlo.negate %{{.*}} {{.*}} : tensor<2xf32>
module @kernel_single_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%slot : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%slot : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}

// -----

// A physical factor of 4 and then a device-local factor of 2 on a dimension of
// 32: a device holds 8 elements, which the kernel's operand, block argument and
// result all show, since the device-local factor stays inside the device's
// tensor. Both slots end up empty.
// CHECK-LABEL: module @kernel_held_then_local
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8xf32>)
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK-NEXT: axes (%[[EMPTY:.*]] : !axis.factor_group<1>, %[[EMPTY]] : !axis.factor_group<1>) {
// CHECK-NEXT: ^bb0(%{{.*}}: tensor<8xf32>):
// CHECK: stablehlo.negate %{{.*}} {{.*}} : tensor<8xf32>
module @kernel_held_then_local {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_held = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %slot_local = axis.product (%l : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %cast_group = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %l : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %global axes (%cast_group : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<4>, %slot_local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%n : tensor<32xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%cast_group : !axis.factor_group<8>) : tensor<4xf32> -> tensor<32xf32>
}

// -----

// A cast keeps the physical factors of its axes. The device-local factor stays
// inside a device's tensor, so the local side has 8 elements.
// CHECK-LABEL: module @cast_drops_device_local
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%{{.*}} : !axis.factor_group<4>) : tensor<32xf32> -> tensor<8xf32>
// CHECK: distributed.CastLocalToGlobal %{{.*}} axes (%{{.*}} : !axis.factor_group<4>) : tensor<8xf32> -> tensor<32xf32>
module @cast_drops_device_local {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %cast_group = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %l : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<32xf32>
  %in = distributed.CastGlobalToLocal %global axes (%cast_group : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
  %out = distributed.CastLocalToGlobal %in axes (%cast_group : !axis.factor_group<8>) : tensor<4xf32> -> tensor<32xf32>
}

// -----

// An all-gather edge: a tensor of 8x8 held on both dimensions (1x1 per device)
// gathers its major dimension. The collective is rebuilt over per-device
// types, 8x1 on the output side.
// CHECK-LABEL: module @collective_relayout_rebuilt
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on %{{.*}} : <64> to tensor<8x1xf32> on %{{.*}} : <64> reduces () maps
// CHECK: distributed.Await %{{.*}} : <tensor<8x1xf32>> -> tensor<8x1xf32>
module @collective_relayout_rebuilt {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>
  %local = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %major = axis.factor %p#0 : !distributed.physical_comm_axis<8, 8> <8, 1>
  %minor = axis.factor %p#1 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %gathered = axis.factor %local : !distributed.device_local_axis<8> <8, 1>
  %major_group = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>)
  %minor_group = axis.product (%minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %gathered_group = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %mesh_out = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %lhs = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %rhs = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<64>] [!axis.factor_group<64>]
  %global = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%major_group : !axis.factor_group<8>, %minor_group : !axis.factor_group<8>) : tensor<8x8xf32> -> tensor<1x1xf32>
  %h = distributed.Collective %in : tensor<1x1xf32> on %mesh_in : <64> to tensor<1x1xf32> on %mesh_out : <64> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%gathered_group : !axis.factor_group<8>, %minor_group : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<8x8xf32>
}

// -----

// A tensor of 8 held by an axis of 8 is reduced with a maximum over an axis of
// 16 it isn't held on: the collective is rebuilt with that group and its body,
// and is an all-reduce since the output is replicated over the axis.
// CHECK-LABEL: module @collective_reduction_rebuilt
// CHECK: distributed.Collective %{{.*}} : tensor<1xf32> on %{{.*}} : <128> to tensor<1xf32> on %{{.*}} : <128> reduces (%{{.*}} : !axis.factor_group<16>) maps
// CHECK: stablehlo.maximum
// CHECK: distributed.Await %{{.*}} : <tensor<1xf32>> -> tensor<1xf32>
module @collective_reduction_rebuilt {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 16>, !distributed.physical_comm_axis<16, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 16>, !distributed.physical_comm_axis<16, 1>
  %f8 = axis.factor %p#0 : !distributed.physical_comm_axis<8, 16> <8, 1>
  %f16 = axis.factor %p#1 : !distributed.physical_comm_axis<16, 1> <16, 1>
  %held = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 8, 1>)
  %mesh_in = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 8, 1>, %f16 : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 16, 1>)
  %reduced = axis.product (%f16 : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 16, 1>)
  %map = axis.map %held to %held : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %h = distributed.Collective %in : tensor<1xf32> on %mesh_in : <128> to tensor<1xf32> on %held : <8> reduces (%reduced : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%held : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
}

// -----

// A reduction group of a physical factor and a device-local one: the kernel's
// dot_general sums the device-local part on each device, so the rebuilt
// collective reduces over the physical factor of 2 alone, with the original
// body.
// CHECK-LABEL: module @collective_mixed_reduction_rebuilt
// CHECK: stablehlo.dot_general
// CHECK: distributed.Collective %{{.*}} : tensor<1xf32> on %{{.*}} : <4> to tensor<1xf32> on %{{.*}} : <4> reduces (%{{.*}} : !axis.factor_group<2>) maps
// CHECK: stablehlo.add
module @collective_mixed_reduction_rebuilt {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f2a = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2b = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %l8 = axis.factor %local_axis : !distributed.device_local_axis<8> <8, 1>
  %batch = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %summed = axis.product (%f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %batch to %batch : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %x = stablehlo.constant dense<1.0> : tensor<2x16xf32>
  %w = stablehlo.constant dense<1.0> : tensor<16xf32>
  %x_local = distributed.CastGlobalToLocal %x axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
  %w_local = distributed.CastGlobalToLocal %w axes (%summed : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x_local : tensor<1x1xf32>, %w_local : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<16>) {
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<16xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>, tensor<16xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
  %h = distributed.Collective %r : tensor<1xf32> on %mesh_in : <32> to tensor<1xf32> on %batch : <2> reduces (%summed : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%batch : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
}

// -----

// A physical reduction group beside a device-local one: the kernel's
// dot_general sums the device-local part on each device, so the rebuilt
// collective carries the physical group alone, with its body.
// CHECK-LABEL: module @collective_physical_and_device_local_groups_rebuilt
// CHECK: stablehlo.dot_general
// CHECK: distributed.Collective %{{.*}} : tensor<1xf32> on %{{.*}} : <4> to tensor<1xf32> on %{{.*}} : <4> reduces (%{{.*}} : !axis.factor_group<2>) maps
// CHECK: stablehlo.add
module @collective_physical_and_device_local_groups_rebuilt {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f2a = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2b = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %l8 = axis.factor %local_axis : !distributed.device_local_axis<8> <8, 1>
  %batch = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %summed = axis.product (%f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %physical = axis.product (%f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %device_local = axis.product (%l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %batch to %batch : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %x = stablehlo.constant dense<1.0> : tensor<2x16xf32>
  %w = stablehlo.constant dense<1.0> : tensor<16xf32>
  %x_local = distributed.CastGlobalToLocal %x axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
  %w_local = distributed.CastGlobalToLocal %w axes (%summed : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x_local : tensor<1x1xf32>, %w_local : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<16>) {
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<16xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>, tensor<16xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
  %h = distributed.Collective %r : tensor<1xf32> on %mesh_in : <32> to tensor<1xf32> on %batch : <2> reduces (%physical : !axis.factor_group<2>, %device_local : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }, {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%batch : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
}

// -----

// A tensor of 8 whose partial sums over an axis of 4 are summed and scattered:
// the output holds the reduced digit, so the rebuilt collective is a
// reduce-scatter with the original body.
// CHECK-LABEL: module @collective_reduce_scatter_rebuilt
// CHECK: distributed.Collective %{{.*}} : tensor<8xf32> on %{{.*}} : <4> to tensor<2xf32> on %{{.*}} : <4> reduces (%{{.*}} : !axis.factor_group<4>) maps
// CHECK: stablehlo.add
// CHECK: distributed.Await %{{.*}} : <tensor<2xf32>> -> tensor<2xf32>
module @collective_reduce_scatter_rebuilt {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p : !distributed.physical_comm_axis<4, 1> <4, 1>
  %held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<8xf32> 0
  %tile_out = axis.getaxis tensor<2xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs = axis.product (%lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %rhs = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>) : tensor<8xf32> -> tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %held : <4> to tensor<2xf32> on %held : <4> reduces (%held : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<2xf32>> -> tensor<2xf32>
  %result = distributed.CastLocalToGlobal %out axes (%held : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}

// -----

// A reduction over a device-local factor needs no collective: the kernel's
// dot_general already summed the whole dimension on each device, so the Await's
// consumer takes the kernel's result.
// CHECK-LABEL: module @collective_device_local_reduction_dropped
// CHECK: %[[KERNEL:.*]] = distributed.DistributedKernel
// CHECK: stablehlo.dot_general
// CHECK-NOT: distributed.Collective
// CHECK-NOT: distributed.Await
// CHECK: distributed.CastLocalToGlobal %[[KERNEL]] axes
module @collective_device_local_reduction_dropped {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %l8 = axis.factor %local_axis : !distributed.device_local_axis<8> <8, 1>
  %batch = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %summed = axis.product (%l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %batch to %batch : [!axis.factor_group<2>] [!axis.factor_group<2>]
  %x = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %w = stablehlo.constant dense<1.0> : tensor<8xf32>
  %x_local = distributed.CastGlobalToLocal %x axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %w_local = distributed.CastGlobalToLocal %w axes (%summed : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x_local : tensor<1x1xf32>, %w_local : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %summed : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<2x8xf32>, %arg1: tensor<8xf32>):
    %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x8xf32>, tensor<8xf32>) -> tensor<2xf32>
    distributed.DistributedYield (%d : tensor<2xf32>)
  }
  %h = distributed.Collective %r : tensor<1xf32> on %mesh_in : <16> to tensor<1xf32> on %batch : <2> reduces (%summed : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%batch : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
}

// -----

// A kernel holding only an fft lowers through the dft base case instead of
// Shardy: the transformed dimension is device-local, and the batch dimension is
// held by the physical axis of 2. The base case squeezes the device's batch of
// one away before the fft.
// CHECK-LABEL: module @kernel_dft_base_case
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x8xcomplex<f32>>)
// CHECK-NEXT: -> (tensor<1x8xcomplex<f32>>)
// CHECK-NEXT: axes (%{{.*}} : !axis.factor_group<1>) {
// CHECK-NEXT: ^bb0(%{{.*}}: tensor<1x8xcomplex<f32>>):
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
// CHECK: distributed.DistributedYield (%{{.*}} : tensor<1x8xcomplex<f32>>)
module @kernel_dft_base_case {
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
    %t = stablehlo.fft %arg0, type =  FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A call is a boundary like a kernel, with its callee's types global: its
// operand and result are the per-device tensors of its physical factors (16
// over the physical 2 is 8), and the callee's own signature is unchanged.
// CHECK-LABEL: module @call_boundary
// CHECK: function_type = (tensor<16xf32>) -> tensor<16xf32>
// CHECK: distributed.CastGlobalToLocal %{{.*}} axes (%{{.*}} : !axis.factor_group<2>) : tensor<16xf32> -> tensor<8xf32>
// CHECK: distributed.DistributedCall @callee (%{{.*}} : tensor<8xf32>) {{.*}}
// CHECK-NEXT: -> (tensor<8xf32>)
// CHECK-NEXT: axes (%{{.*}} : !axis.factor_group<2>)
module @call_boundary {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  "distributed.DistributedFunction"(%group) <{
    argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>,
    function_type = (tensor<16xf32>) -> tensor<16xf32>,
    output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>,
    sym_name = "callee",
    sym_visibility = "private"
  }> ({
  ^bb0(%arg0: tensor<16xf32>):
    distributed.DistributedYield (%arg0 : tensor<16xf32>)
  }) : (!axis.factor_group<8>) -> ()
  %global = stablehlo.constant dense<0.0> : tensor<16xf32>
  %local = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<8>) : tensor<16xf32> -> tensor<2xf32>
  %call = distributed.DistributedCall @callee (%local : tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<8>)
  %out = distributed.CastLocalToGlobal %call axes (%group : !axis.factor_group<8>) : tensor<2xf32> -> tensor<16xf32>
}

// -----

// An unstrided fft nested in a conditional branch is left to Shardy, not the dft base case.
// CHECK-LABEL: module @kernel_dft_nested_in_region
// CHECK: ^bb0(%{{.*}}: tensor<1x8xcomplex<f32>>):
// CHECK: "stablehlo.if"
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [8] {{.*}} : (tensor<1x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK-NOT: distributed.ManualComputation
module @kernel_dft_nested_in_region {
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
    %pred = stablehlo.constant dense<true> : tensor<i1>
    %w = "stablehlo.if"(%pred) ({
      %f = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
      stablehlo.return %f : tensor<2x8xcomplex<f32>>
    }, {
      stablehlo.return %arg0 : tensor<2x8xcomplex<f32>>
    }) {distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<i1>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%w : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A splat constant held over a physical axis of 2 becomes a local splat of the
// device's 4 elements: every device's tile is the same, so no slice is built.
// CHECK-LABEL: module @kernel_splat_constant
// CHECK: axes (%{{.*}}) {
// CHECK-NEXT: %[[SPLAT:.*]] = stablehlo.constant dense<7> : tensor<4xi32>
// CHECK-NEXT: distributed.DistributedYield (%[[SPLAT]] : tensor<4xi32>)
module @kernel_splat_constant {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<4xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<7> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// -----

// A dense constant whose sharding leaves its dimension whole on every device
// keeps its literal, with no slice.
// CHECK-LABEL: module @kernel_unsharded_constant
// CHECK: axes (%{{.*}}) {
// CHECK-NEXT: %[[CONSTANT:.*]] = stablehlo.constant
// CHECK-SAME: dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
// CHECK-NEXT: distributed.DistributedYield (%[[CONSTANT]] : tensor<8xi32>)
module @kernel_unsharded_constant {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<8xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
    distributed.DistributedYield (%c : tensor<8xi32>)
  }
}

// -----

// A kernel partitioned over a replication axis keeps its operand, block
// argument and result at the full extent: a replication factor divides
// nothing, since every device holds the whole dimension. The slot is emptied.
// CHECK-LABEL: module @kernel_replication_axis
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<4xf32>)
// CHECK-NEXT: -> (tensor<4xf32>)
// CHECK-NEXT: axes (%{{.*}} : !axis.factor_group<1>) {
// CHECK-NEXT: ^bb0(%{{.*}}: tensor<4xf32>):
module @kernel_replication_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %repl = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rf = axis.factor %repl : !distributed.replication_axis<4><4, 1>
  %rg = axis.product (%rf : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %input = tensor.empty() : tensor<4xf32>
  %r = distributed.DistributedKernel (%input : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%rg : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4xf32>)
  }
}
