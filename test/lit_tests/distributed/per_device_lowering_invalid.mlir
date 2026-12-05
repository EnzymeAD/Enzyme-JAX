// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-per-device-lowering %s

// distributed-per-device-lowering reads every kernel, body op and collective
// before it changes anything, and fails with the reason for each one it can't
// lower.

// A logical mesh axis has no physical digits, so a kernel over one can't be read.
// (The pass takes physical bindings only.)
module @negative_logical_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %logical = distributed.LogicalMeshAxes 4 : !distributed.logical_mesh_axis<4>
  // expected-error@below {{a logical mesh axis has no physical digits}}
  %f = axis.factor %logical : !distributed.logical_mesh_axis<4> <4, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }
}

// -----

// A collective's operand must come from an op that declares its partitioning.
// The pass fails with the reason the layout reader gives.
module @negative_unanchored_operand {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %in = tensor.empty() : tensor<2xf32>
  // expected-error@below {{the collective's operand isn't produced by an op that declares its partitioning}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// The consumers of a collective's result must declare one layout.
module @negative_conflicting_consumers {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  // expected-error@below {{the consumers of the collective's result declare different partitionings}}
  %h = distributed.Collective %in : tensor<2xf32> on %group : <2> to tensor<4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %whole = distributed.AnchorPartitioning %out axes (%none : !axis.factor_group<1>) : tensor<4xf32>
  %split = distributed.AnchorPartitioning %out axes (%group : !axis.factor_group<2>) : tensor<4xf32>
}

// -----

// A reduction over a physical digit whose body isn't an associative reduction
// can't be carried by the rebuilt collective.
module @negative_unknown_reduction_body {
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
  // expected-error@below {{the reduction body of this collective isn't a known associative reduction, so the per-device lowering can't carry it}}
  %h = distributed.Collective %in : tensor<1xf32> on %mesh_in : <128> to tensor<1xf32> on %held : <8> reduces (%reduced : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.subtract %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%held : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
}

// -----

// An fft over a dimension that a physical axis holds isn't admitted by its base
// case, which transforms whole dimensions.
module @negative_fft_transform_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x8xcomplex<f32>>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<2x8xcomplex<f32>> -> tensor<2x4xcomplex<f32>>
  %r = distributed.DistributedKernel (%in : tensor<2x4xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    -> (tensor<2x4xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x8xcomplex<f32>>):
    // expected-error@below {{the base case of this operator doesn't admit its assignment}}
    %t = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<2x4xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A dynamic_slice whose sliced dimension a physical axis holds isn't admitted
// by its base case, which slices each device's tile at the global start.
module @negative_dynamic_slice_sliced_held {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x8xf32> -> tensor<2x8xf32>
  %r = distributed.DistributedKernel (%in : tensor<2x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    // expected-error@below {{this dynamic_slice holds a sliced dimension, or a full-extent dimension differently on its operand and result}}
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [2, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xf32> -> tensor<2x8xf32>
}

// -----

// A dynamic_slice whose operand holds a full-extent dimension that its result
// doesn't isn't admitted: each device's result tile would need the others'.
module @negative_dynamic_slice_full_extent_held_differently {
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
    -> (tensor<1x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    // expected-error@below {{this dynamic_slice holds a sliced dimension, or a full-extent dimension differently on its operand and result}}
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [1, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    distributed.DistributedYield (%s : tensor<1x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<1x8xf32> -> tensor<1x8xf32>
}

// -----

// The same with the result's dimension split into the same digits, one kept on
// the device by a device-local axis: the digits match but their holding doesn't.
module @negative_dynamic_slice_full_extent_held_by_other_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %kept = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>, %split : !axis.factor_group<2>) : tensor<4x8xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%in : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>, %kept : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    // expected-error@below {{this dynamic_slice holds a sliced dimension, or a full-extent dimension differently on its operand and result}}
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [1, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    distributed.DistributedYield (%s : tensor<1x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%none : !axis.factor_group<1>, %kept : !axis.factor_group<2>) : tensor<1x4xf32> -> tensor<1x8xf32>
}

// -----

// A dynamic_slice whose operand and result hold a full-extent dimension at the
// same digit but at different strides isn't admitted: the held digits pick
// different elements on the two sides.
module @negative_dynamic_slice_full_extent_held_at_other_weight {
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
  %lb = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %lb2 = axis.factor %lb : !distributed.device_local_axis<2> <2, 1>
  %k2 = axis.product (%lb2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %inAxes = axis.product (%la4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %outAxes = axis.product (%lb2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>, %inAxes : !axis.factor_group<8>) : tensor<4x8xf32> -> tensor<4x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<4x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1, 0]] : unreduced_axes = []>]>
    -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [2, 0]] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>, %k4 : !axis.factor_group<4>, %k2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x8xf32>):
    %i = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<1> : tensor<i32>
    %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
    // expected-error@below {{this dynamic_slice holds a sliced dimension, or a full-extent dimension differently on its operand and result}}
    %s = stablehlo.dynamic_slice %arg0, %i, %z, sizes = [1, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1, 0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [2, 0]] : unreduced_axes = []>]>} : (tensor<4x8xf32>, tensor<i32>, tensor<i32>) -> tensor<1x8xf32>
    distributed.DistributedYield (%s : tensor<1x8xf32>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%none : !axis.factor_group<1>, %outAxes : !axis.factor_group<4>) : tensor<1x2xf32> -> tensor<1x8xf32>
}

// -----

// A kernel with a result that is not a ranked tensor: the lowering types
// tensors by their dimensions.
module @negative_unranked_kernel_result {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  // expected-error@below {{the per-device lowering reads ranked tensors only}}
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (f32) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes () {
    %c = arith.constant 1.0 : f32
    distributed.DistributedYield (%c : f32)
  }
}

// -----

// A kernel operand that its producer did not retype to its per-device type,
// tensor<4xf32>: the global 8 divided by the physical factor alone. The
// verifier accepts the operand's tensor<2xf32>, since 8 is 2 times both
// factors' extents, but the lowered body's argument is tensor<4xf32>.
module @negative_kernel_operand_not_per_device {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  // expected-remark@+2 {{operand 0's actual type 'tensor<2xf32>' doesn't match}}
  // expected-error@below {{this kernel's operand of type 'tensor<2xf32>' doesn't match the per-device type 'tensor<4xf32>' of its lowered body's argument}}
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
}

// -----

// A held dense constant nested in a region, where the coordinates its base case reads can't be hoisted.
module @negative_dense_constant_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body}}
      %k = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[0, 2, 4, 6, 8, 10, 12, 14]> : tensor<8xi32>
      %bound = stablehlo.constant dense<3> : tensor<i32>
      %lt = stablehlo.compare LT, %i, %bound : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %lt : tensor<i1>
    } do {
      %one = stablehlo.constant dense<1> : tensor<i32>
      %next = stablehlo.add %i, %one : tensor<i32>
      stablehlo.return %next : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A held iota along its own dimension nested in a region, where the coordinates its base case reads can't be hoisted.
module @negative_iota_held_dimension_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %axes = distributed.GetPhysicalMeshAxes @physical_mesh : !distributed.physical_comm_axis<2, 1>
  %factor = axis.factor %axes : !distributed.physical_comm_axis<2, 1><2, 1>
  %group = axis.product (%factor : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body}}
      %k = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xi32>
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A collective with two reduction groups: the rebuilt one carries a single
// group, so the pass says so rather than merging them.
module @negative_two_reduction_groups {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f2a = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2b = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group_a = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %group_b = axis.product (%f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %mesh_in = axis.product (%f2a : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %map = axis.map %none to %none : [!axis.factor_group<1>] [!axis.factor_group<1>]
  %global = stablehlo.constant dense<1.0> : tensor<1xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>) : tensor<1xf32> -> tensor<1xf32>
  // expected-error@below {{the per-device lowering carries one reduction group per collective}}
  %h = distributed.Collective %in : tensor<1xf32> on %mesh_in : <4> to tensor<1xf32> on %none : <1> reduces (%group_a : !axis.factor_group<2>, %group_b : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }, {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<1xf32> -> tensor<1xf32>
}

// -----

// A position-dependent op over a dimension that holds a mesh digit is rejected.
module @negative_position_dependent_strided {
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
    // expected-error@below {{this operator's dimension 0 is position-dependent and holds a mesh digit; the per-device lowering has no base case for it}}
    %v = stablehlo.reverse %arg0, dims = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%v : tensor<32xf32>)
  }
}

// -----

// A gather reducing over its held rows that also holds a sliced offset
// dimension is rejected by its base case, which can't slice that dimension on
// one device's tile.
module @negative_gather_holds_sliced_offset {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<4x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x2xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    // expected-error@below {{this gather holds a dimension its base case can't gather on one device's tile: a sliced offset dimension, a collapsed dimension the indices don't index, that shares its mesh digits with the indices or the result or whose element type has no zero, the index vector dimension, or a dimension held differently on the tensors it spans}}
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 2>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x2xf32>
    distributed.DistributedYield (%g : tensor<6x2xf32>)
  }
}

// -----

// A gather over f8E8M0FNU reducing over its held rows is rejected by its base
// case: the type has no zero for the devices that don't own a row to select.
module @negative_gather_collapsed_held_f8E8M0FNU {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf8E8M0FNU>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf8E8M0FNU> -> tensor<4x4xf8E8M0FNU>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf8E8M0FNU>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf8E8M0FNU>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf8E8M0FNU>, %arg1: tensor<6x1xi32>):
    // expected-error@below {{this gather holds a dimension its base case can't gather on one device's tile: a sliced offset dimension, a collapsed dimension the indices don't index, that shares its mesh digits with the indices or the result or whose element type has no zero, the index vector dimension, or a dimension held differently on the tensors it spans}}
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0]>]>} : (tensor<8x4xf8E8M0FNU>, tensor<6x1xi32>) -> tensor<6x4xf8E8M0FNU>
    distributed.DistributedYield (%g : tensor<6x4xf8E8M0FNU>)
  }
}

// -----

// An overwrite scatter that reduces over its held edges is rejected by its
// base case: its combiner is no reduction, so there is no identity to fill the
// table of every device but one with.
module @negative_scatter_overwrite_holds_edges {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf32> -> tensor<3x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<8x4xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    // expected-error@below {{this scatter holds a dimension its base case can't scatter on one device's tile: a sliced update window dimension, an inserted dimension the indices don't index or that shares its mesh digits with the updates, the index vector dimension, an index batch dimension whose combiner has no identity or that shares its mesh digits with the inputs, or a dimension held differently on the tensors it spans}}
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      stablehlo.return %b : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// A scatter-add holding its rows and its edges on the same mesh digit is
// rejected: each device would see only its own edges' updates, while another
// device's edges may name its rows.
module @negative_scatter_rows_and_edges_one_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %split = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x1xi32> -> tensor<3x1xi32>
  %g_upd = stablehlo.constant dense<2.0> : tensor<6x4xf32>
  %upd = distributed.CastGlobalToLocal %g_upd axes (%split : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<6x4xf32> -> tensor<3x4xf32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<3x1xi32>, %upd : tensor<3x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    axes (%split : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>, %arg2: tensor<6x4xf32>):
    // expected-error@below {{this scatter holds a dimension its base case can't scatter on one device's tile: a sliced update window dimension, an inserted dimension the indices don't index or that shares its mesh digits with the updates, the index vector dimension, an index batch dimension whose combiner has no identity or that shares its mesh digits with the inputs, or a dimension held differently on the tensors it spans}}
    %s = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
    ^bb0(%a: tensor<f32>, %b: tensor<f32>):
      %sum = stablehlo.add %a, %b : tensor<f32>
      stablehlo.return %sum : tensor<f32>
    }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>, tensor<6x4xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%s : tensor<8x4xf32>)
  }
}

// -----

// An op with no base case, whose mesh-digit dimension maps to several factors, is rejected.
module @negative_multi_factor_dimension_strided {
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
    // expected-error@below {{this operator's dimension 0 maps to several factors of its sharding rule and holds a mesh digit; the per-device lowering has no base case for it}}
    %v = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([ij])->([ij]) {i=8, j=4}>} : tensor<32xf32>
    distributed.DistributedYield (%v : tensor<32xf32>)
  }
}

// -----

// A tanh whose operand orders the slots differently from the negate producing it is rejected.
module @negative_operand_differs_from_producer {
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
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    // expected-error@below {{operand 0 of this operator declares a different partitioning than its producer, so one device's tiles don't line up}}
    %t = stablehlo.tanh %n {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%t : tensor<32xf32>)
  }
}

// -----

// A tanh whose operand and result order the slots of one factor differently is rejected.
module @negative_factor_dimensions_differ {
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
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    // expected-error@below {{dimensions of this operator that its sharding rule maps to one factor declare different partitionings, so one device's tiles don't line up}}
    %t = stablehlo.tanh %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%t : tensor<32xf32>)
  }
}

// -----

// A reshape whose held digit is minor in its operand and major in its result is rejected.
module @negative_reshape_digits_differ {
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
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32xf32>):
    // expected-error@below {{the digits of this reshape's operand and result don't line up, so one device's tile isn't a reshape of its operand's}}
    %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%r0 : tensor<8x4xf32>)
  }
}

// -----

// A contiguous reshape whose held digit is minor in its operand and major in its result is rejected.
module @negative_reshape_contiguous_digits_differ {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%slot_local : !axis.factor_group<4>, %slot_held : !axis.factor_group<4>) : tensor<4x4xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>
    axes (%slot_local : !axis.factor_group<4>, %slot_held : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<4x4xf32>):
    // expected-error@below {{the digits of this reshape's operand and result don't line up, so one device's tile isn't a reshape of its operand's}}
    %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>} : (tensor<4x4xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%r0 : tensor<16xf32>)
  }
}

// -----

// A misaligned contiguous reshape nested in a region fails its base case's admission check.
module @negative_reshape_contiguous_digits_differ_nested {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %local_axis = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %l4 = axis.factor %local_axis : !distributed.device_local_axis<4> <4, 1>
  %slot_local = axis.product (%l4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %slot_held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %g_in = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %in = distributed.CastGlobalToLocal %g_in axes (%slot_local : !axis.factor_group<4>, %slot_held : !axis.factor_group<4>) : tensor<4x4xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<i32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
    axes (%slot_local : !axis.factor_group<4>, %slot_held : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<4x4xf32>):
    %init = stablehlo.constant dense<0> : tensor<i32>
    %w = stablehlo.while(%i = %init) : tensor<i32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      // expected-error@below {{the digits of this reshape's operand and result don't line up, so one device's tile isn't a reshape of its operand's}}
      %r0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>} : (tensor<4x4xf32>) -> tensor<16xf32>
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A strided custom call, which has no sharding rule, is rejected.
module @negative_no_sharding_rule_strided {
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
    // expected-warning@+2 {{custom call @foo is unknown to SDY sharding rule registry}}
    // expected-error@below {{the per-device lowering has no sharding rule for this operator, so it can't tell whether its tiles line up}}
    %c = stablehlo.custom_call @foo(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<32xf32>
    distributed.DistributedYield (%c : tensor<32xf32>)
  }
}

// -----

// A base-case reshape nested in a region is rejected, since its coordinates can't be hoisted.
module @negative_base_case_nested_in_region {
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
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32xf32>):
    %w = stablehlo.while(%i = %arg0) : tensor<32xf32>
    cond {
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    } do {
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body, not nested in a region, so that the device coordinates it reads can be hoisted}}
      %r0 = stablehlo.reshape %i {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<2x2x8xf32>
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body, not nested in a region, so that the device coordinates it reads can be hoisted}}
      %r1 = stablehlo.reshape %r0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : (tensor<2x2x8xf32>) -> tensor<32xf32>
      stablehlo.return %r1 : tensor<32xf32>
    }
    distributed.DistributedYield (%w : tensor<32xf32>)
  }
}

// -----

// A strided tanh feeding a negate whose operand orders the slots differently is rejected.
module @negative_strided_producer_contiguous_consumer {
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
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 1]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %t = stablehlo.tanh %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    // expected-error@below {{operand 0 of this operator declares a different partitioning than its producer, so one device's tiles don't line up}}
    %n = stablehlo.negate %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 1]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%n : tensor<32xf32>)
  }
}

// -----

// A base-case reshape whose operand orders its slots differently from the producer is rejected.
module @negative_rewritten_operand_differs_from_producer {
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
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>, %slot_held : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<32xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    // expected-error@below {{operand 0 of this operator declares a different partitioning than its producer, so one device's tiles don't line up}}
    %r0 = stablehlo.reshape %n {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<2x2x8xf32>
    distributed.DistributedYield (%r0 : tensor<2x2x8xf32>)
  }
}

// -----

// A kernel that yields a value with slots ordered differently from its result is rejected.
module @negative_yield_differs_from_kernel_result {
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
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    %t = stablehlo.tanh %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    // expected-error@below {{value 0 yielded by this kernel is declared with a different partitioning than the kernel's result, so one device's tiles don't line up}}
    distributed.DistributedYield (%t : tensor<32xf32>)
  }
}

// -----

// A strided cast feeding a kernel argument declared with the physical factor first is rejected.
module @negative_cast_layout_differs_from_kernel_operand {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %strided = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_phys = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%strided : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
  // expected-error@below {{operand 0 of this operator is declared with a different partitioning than its producer declares, so one device's tiles don't line up}}
  %r = distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_phys : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
}

// -----

// A strided cast consuming a kernel result declared with the physical factor first is rejected.
module @negative_kernel_result_layout_differs_from_cast {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %strided = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_phys = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %c = stablehlo.constant dense<1.0> : tensor<2xf32>
  %r = distributed.DistributedKernel (%c : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_phys : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  }
  // expected-error@below {{operand 0 of this operator is declared with a different partitioning than its producer declares, so one device's tiles don't line up}}
  %out = distributed.CastLocalToGlobal %r axes (%strided : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}

// -----

// A term kernel whose term carries a partial value through is rejected: its
// direct lowering doesn't model partial values. (A kernel's arguments can't be
// unreduced, so only the term's own declaration names the partial input.)
module @negative_term_kernel_with_unreduced_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p0:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %batch = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %fr = axis.factor %p0#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %partial = axis.product (%fr : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %in = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %out = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<8x2xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%in : !axis.factor_group<8>, %batch : !axis.factor_group<2>) : tensor<8x2xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0]] : unreduced_axes = [3]>]>
    axes (%batch : !axis.factor_group<2>, %in : !axis.factor_group<8>, %out : !axis.factor_group<8>, %partial : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x2xcomplex<f32>>):
    // expected-error@below {{this operator is lowered in a term kernel, which doesn't carry unreduced axes}}
    %t = distributed.Term "dft"(%arg0) roles <([i, k])->([j, k]) {i=8, j=8, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = [3]>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0]] : unreduced_axes = [3]>]>} : (tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<8x2xcomplex<f32>>)
  }
}

// -----

// A base case can carry a partial value through but not create one: a
// non-splat constant whose result is unreduced over an axis would need a
// leader mask, which its base case doesn't build.
module @negative_base_case_creates_unreduced_axes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>]
  %p0:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>
  %fm = axis.factor %p0#0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %fk = axis.factor %p0#1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %slot_m = axis.product (%fm : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %slot_k = axis.product (%fk : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = [1]>]>
    axes (%slot_m : !axis.factor_group<2>, %slot_k : !axis.factor_group<4>) {
  ^bb0:
    // expected-error@below {{this operator is lowered by its base case, which can carry a partial value through but can't create one: a result is unreduced over axis 1, which no operand is}}
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = [1]>]>} dense<[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]> : tensor<2x4xf32>
    distributed.DistributedYield (%c : tensor<2x4xf32>)
  }
}

// -----

// A gather builds a partial result only over the mesh axes it reduces over: a
// result unreduced over an axis no operand holds or carries is rejected.
module @negative_gather_creates_unheld_partial {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%slot_a : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0, 1]>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    // expected-error@below {{this operator is lowered by its base case, which creates a partial value only over the axes it reduces over on the mesh: a result is unreduced over axis 1, which it doesn't reduce over on the mesh and no operand carries}}
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0, 1]>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A gather's mask covers only the mesh digits of its rows: a result unreduced
// over a device-local axis that the rows also hold is rejected, since no
// other device holds the rest of that sum.
module @negative_gather_partial_over_device_local_axis {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %local = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %slot_mesh = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %slot_local = axis.product (%local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %rows = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %local : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<2x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0, 1]>]>
    axes (%slot_mesh : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    // expected-error@below {{a result is unreduced over axis 1, which it doesn't reduce over on the mesh and no operand carries}}
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = [0, 1]>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}

// -----

// A base-case fft without the sharding attributes its layout is read from is rejected.
module @negative_base_case_without_shardings {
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
    // expected-error@below {{this operator is lowered by its base case, which needs its distributed.argument_shardings attribute}}
    %t = stablehlo.fft %arg0, type = FFT, length = [8] : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A contiguous reshape nested in a region without its argument shardings is rejected.
module @negative_base_case_nested_without_shardings {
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
      // expected-error@below {{this operator is lowered by its base case, which needs its distributed.argument_shardings attribute}}
      %r0 = stablehlo.reshape %arg0 {distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<4x4xf32>
      stablehlo.return %i : tensor<i32>
    }
    distributed.DistributedYield (%w : tensor<i32>)
  }
}

// -----

// A strided base case nested in a loop body is rejected.
module @negative_strided_constant_nested_in_region {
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
    %init = stablehlo.constant dense<0.0> : tensor<8xf32>
    %w = "stablehlo.while"(%init) ({
    ^bb0(%i: tensor<8xf32>):
      %t = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %t : tensor<i1>
    }, {
    ^bb0(%i: tensor<8xf32>):
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body}}
      %k = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
      stablehlo.return %k : tensor<8xf32>
    }) : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%w : tensor<8xf32>)
  }
}

// -----

// An exit cast whose global value is also used inside the entry is rejected.
module @negative_strided_exit_cast_other_use {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    // expected-error@below {{a strided result of the entry function is also used inside it}}
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    %again = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    distributed.DistributedYield (%global : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// A strided entry boundary cast listing a replication factor is rejected.
module @negative_strided_boundary_replication {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %replication_axis = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep = axis.factor %replication_axis : !distributed.replication_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %rep : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<16xf32>) -> (), output_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<16xf32>):
    // expected-error@below {{can't list a replication factor}}
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<8>) : tensor<16xf32> -> tensor<2xf32>
    distributed.DistributedYield ()
  }) : (!axis.factor_group<8>) -> ()
}

// -----

// A strided result of the entry function returned twice is rejected.
module @negative_strided_exit_cast_returned_twice {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> (tensor<8xf32>, tensor<8xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    // expected-error@below {{a strided result of the entry function is also used inside it}}
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    distributed.DistributedYield (%global : tensor<8xf32>, %global : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// Two casts of one entry argument, one of them strided, are rejected.
module @negative_strided_entry_argument_two_casts {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    // expected-error@below {{a strided argument of the entry function is also used by another cast or at its global type inside it}}
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    // expected-error@below {{a strided argument of the entry function is also used by another cast or at its global type inside it}}
    %again = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    %global = distributed.CastLocalToGlobal %local axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
    distributed.DistributedYield (%global : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// A strided entry argument also returned at its global type is rejected.
module @negative_strided_entry_argument_used_globally {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  "distributed.DistributedFunction"(%group) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>) -> tensor<8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>):
    // expected-error@below {{a strided argument of the entry function is also used by another cast or at its global type inside it}}
    %local = distributed.CastGlobalToLocal %arg0 axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// A kernel marked as a derivation unit has no per-device lowering yet, even
// though the same kernel lowers unmarked.
module @negative_derivation_unit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot = axis.product (%f : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<4xf32>
  // expected-error@below {{no lowering for a derivation unit yet}}
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%slot : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%n : tensor<8xf32>)
  } {distributed.derivation_unit}
}

// -----

// A program-form term has no Shardy rule to fall back on, so even a term with
// no strided tile must be lowered by its base case, directly in the kernel's
// body.
module @negative_term_nested_in_region {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %batch = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %sorted = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %global = stablehlo.constant dense<1.0> : tensor<8x2xf32>
  %x = distributed.CastGlobalToLocal %global axes (%sorted : !axis.factor_group<8>, %batch : !axis.factor_group<2>) : tensor<8x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %sorted : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<8x2xf32>):
    %w = stablehlo.while(%i = %arg0) : tensor<8x2xf32>
    cond {
      %c = stablehlo.constant dense<true> : tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      // expected-error@below {{this operator's base case must be lowered directly in its kernel's body, not nested in a region, so that the device coordinates it reads can be hoisted}}
      %t = distributed.Term "sort"(%i) roles <([i, j])->([i, j]) {i=8, j=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<8x2xf32>) -> tensor<8x2xf32>
      stablehlo.return %t : tensor<8x2xf32>
    }
    distributed.DistributedYield (%w : tensor<8x2xf32>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%sorted : !axis.factor_group<8>, %batch : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<8x2xf32>
}

// -----

// A term whose base case communicates is lowered only as a term kernel. Beside
// another op it would go to Shardy in a manual computation, which can't lower
// the collective its held swapped digit needs.
module @negative_communicating_term_beside_other_op {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%g: tensor<2x2x2xf32>) -> tensor<2x2x2xf32> {
    %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
    %held = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
    %a1 = distributed.DeviceLocalAxis 2 : <2>
    %f1 = axis.factor %a1 : !distributed.device_local_axis<2> <2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %a2 = distributed.DeviceLocalAxis 2 : <2>
    %f2 = axis.factor %a2 : !distributed.device_local_axis<2> <2, 1>
    %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
    %r = distributed.DistributedKernel (%x : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
      -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
      axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
    ^bb0(%arg0: tensor<2x2x2xf32>):
      // expected-error@below {{this operator's base case communicates, so it must be lowered as a term kernel}}
      %t = distributed.Term "srt_swap"(%arg0) roles <([i, j, k])->([i, j, k]) {i=2, j=2, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
      %n = stablehlo.negate %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : tensor<2x2x2xf32>
      distributed.DistributedYield (%n : tensor<2x2x2xf32>)
    }
    %y = distributed.CastLocalToGlobal %r axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) : tensor<1x1x1xf32> -> tensor<2x2x2xf32>
    return %y : tensor<2x2x2xf32>
  }
}

// -----

// A term kernel's operand that isn't at its per-device type: a constant at the
// type local to every slot, which the verifier accepts, where the per-device
// type keeps the device-local column whole.
module @negative_term_kernel_operand_not_per_device {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() -> tensor<2x4xcomplex<f32>> {
    %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
    %row = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 4 : <4>
    %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
    %column = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
    %x = stablehlo.constant dense<(1.0, 0.0)> : tensor<1x1xcomplex<f32>>
    // expected-error@below {{this kernel's operand of type 'tensor<1x1xcomplex<f32>>' doesn't match the per-device type 'tensor<1x4xcomplex<f32>>' of its lowered body's argument}}
    %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) {
    ^bb0(%arg0: tensor<2x4xcomplex<f32>>):
      %t = distributed.Term "twiddle"(%arg0) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<2x4xcomplex<f32>>)
    }
    %y = distributed.CastLocalToGlobal %r axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) : tensor<1x1xcomplex<f32>> -> tensor<2x4xcomplex<f32>>
    return %y : tensor<2x4xcomplex<f32>>
  }
}

// -----

// A term kernel's reshape glue that moves the held digit to another position
// of the global order, so a device's tile of its result isn't a reshape of
// its tile of the operand.
module @negative_term_kernel_reshape_moves_held_digit {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%g: tensor<4x2xcomplex<f32>>) -> tensor<2x2x2xcomplex<f32>> {
    %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
    %held = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
    %a1 = distributed.DeviceLocalAxis 2 : <2>
    %f1 = axis.factor %a1 : !distributed.device_local_axis<2> <2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %a2 = distributed.DeviceLocalAxis 2 : <2>
    %f2 = axis.factor %a2 : !distributed.device_local_axis<2> <2, 1>
    %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %in = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %x = distributed.CastGlobalToLocal %g axes (%in : !axis.factor_group<4>, %s2 : !axis.factor_group<2>) : tensor<4x2xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
    %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
      -> (tensor<1x1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>
      axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
    ^bb0(%arg0: tensor<4x2xcomplex<f32>>):
      // expected-error@below {{the digits of this reshape's operand and result don't line up, so one device's tile isn't a reshape of its operand's}}
      %0 = stablehlo.reshape %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>} : (tensor<4x2xcomplex<f32>>) -> tensor<2x2x2xcomplex<f32>>
      %t = distributed.Term "twiddle"(%0) roles <([i, j, k])->([i, j, k]) {i=2, j=2, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2]] : unreduced_axes = []>]>} : (tensor<2x2x2xcomplex<f32>>) -> tensor<2x2x2xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<2x2x2xcomplex<f32>>)
    } {distributed.derivation_term = array<i64: 0, 0>}
    %y = distributed.CastLocalToGlobal %r axes (%s1 : !axis.factor_group<2>, %held : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) : tensor<1x1x1xcomplex<f32>> -> tensor<2x2x2xcomplex<f32>>
    return %y : tensor<2x2x2xcomplex<f32>>
  }
}

// -----

// A base case that emits StableHLO communication (test_shift's permute)
// beside another op is not a term kernel, and Shardy can't lower the permute.
module @negative_shift_beside_other_op {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%g: tensor<4xf32>) -> tensor<4xf32> {
    %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
    %held = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
    %a1 = distributed.DeviceLocalAxis 2 : <2>
    %f1 = axis.factor %a1 : !distributed.device_local_axis<2> <2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %whole = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
      axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>) {
    ^bb0(%arg0: tensor<4xf32>):
      // expected-error@below {{this operator's base case communicates, so it must be lowered as a term kernel}}
      %t = distributed.Term "test_shift"(%arg0) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      %n = stablehlo.negate %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<4xf32>
      distributed.DistributedYield (%n : tensor<4xf32>)
    }
    %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    return %y : tensor<4xf32>
  }
}

// -----

// A rotate whose strip, 5 elements, is wider than a block's run of 4: its
// base case doesn't admit the assignment, and the error says why.
module @negative_rotate_wider_than_run {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f1 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l1 : !distributed.device_local_axis<2> <2, 1>
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4> <4, 1>
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8> <8, 1>
  %rows = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %columns = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  "distributed.DistributedFunction"(%rows, %columns) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<32x8xf32>) -> tensor<32x8xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%u: tensor<32x8xf32>):
    %x = distributed.CastGlobalToLocal %u axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>) : tensor<32x8xf32> -> tensor<1x1xf32>
    %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>) {
    ^bb0(%data: tensor<32x8xf32>):
      // expected-error@below {{a rotate's base case moves one strip of min(amount, N - amount) elements between neighbouring blocks: its output is laid out as its input, and where a mesh digit holds the rotated dimension, no local digit sits between two held ones and the strip fits in a block's run}}
      %t = distributed.Term "rotate"(%data) roles <([i, j])->([i, j]) {i=32, j=8}> params {amount = 5, dimension = 0} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<32x8xf32>) -> tensor<32x8xf32>
      distributed.DistributedYield (%t : tensor<32x8xf32>)
    }
    %y = distributed.CastLocalToGlobal %r axes (%rows : !axis.factor_group<32>, %columns : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<32x8xf32>
    distributed.DistributedYield (%y : tensor<32x8xf32>)
  }) : (!axis.factor_group<32>, !axis.factor_group<8>) -> ()
}

// -----

// A strided barrier whose result declares a different partitioning than its
// operand is rejected, since it passes each device's tile through unchanged.
module @negative_barrier_partitioning_differs_strided {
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
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 1]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    // expected-error@below {{result 0 of this barrier declares a different partitioning than its operand, so one device's tiles don't line up}}
    %b = "stablehlo.optimization_barrier"(%arg0) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2, 1]] : unreduced_axes = []>]>} : (tensor<32xf32>) -> tensor<32xf32>
    distributed.DistributedYield (%b : tensor<32xf32>)
  }
}

// -----

// A slice reducing over its held rows that also holds its narrow column slice
// on the result is rejected by its base case, which slices that dimension only
// whole on each device's tile.
module @negative_slice_holds_narrow_result {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_x = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%slot_a : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x8xf32> -> tensor<4x8xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x8xf32>):
    // expected-error@below {{this slice holds a dimension its base case can't slice on one device's tile: a sliced dimension wider than half of it or of an element type with no zero, a sliced dimension on its result, or a whole dimension held differently on its operand and result}}
    %s = stablehlo.slice %arg0 [3:4, 2:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>} : (tensor<8x8xf32>) -> tensor<1x2xf32>
    distributed.DistributedYield (%s : tensor<1x2xf32>)
  }
}

// -----

// A slice reducing over its held rows that also holds its wide column slice
// (6 of 8) on the operand is rejected by its base case, which slices such a
// dimension only where every device holds it whole.
module @negative_slice_holds_wide_operand {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %g_x = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %x = distributed.CastGlobalToLocal %g_x axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) : tensor<8x8xf32> -> tensor<4x4xf32>
  %r = distributed.DistributedKernel (%x : tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x6xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x8xf32>):
    // expected-error@below {{this slice holds a dimension its base case can't slice on one device's tile: a sliced dimension wider than half of it or of an element type with no zero, a sliced dimension on its result, or a whole dimension held differently on its operand and result}}
    %s = stablehlo.slice %arg0 [3:4, 1:7] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x8xf32>) -> tensor<1x6xf32>
    distributed.DistributedYield (%s : tensor<1x6xf32>)
  }
}

// -----

// A gather that reduces over no mesh digit but declares a result unreduced
// over an axis that no operand carries is still rejected by its base case.
module @negative_gather_invents_partial {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %fa = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fb = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %slot_a = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %slot_b = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%none : !axis.factor_group<1>, %slot_a : !axis.factor_group<2>) : tensor<8x4xf32> -> tensor<8x2xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  %r = distributed.DistributedKernel (%table : tensor<8x2xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = [1]>]>
    axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    // expected-error@below {{a result is unreduced over axis 1, which it doesn't reduce over on the mesh and no operand carries}}
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = [1]>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%g : tensor<6x4xf32>)
  }
}
