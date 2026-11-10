// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-per-device-lowering %s

// distributed-per-device-lowering reads every kernel, body op and collective
// before it changes anything, and fails with the reason for each one it can't
// lower.

// A kernel whose dimension lists a device-local factor between two physical
// ones: Shardy can't tile it as one block, so the kernel and the body op that
// carries the layout are both reported.
module @negative_strided_kernel {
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
  %in = stablehlo.constant dense<1.0> : tensor<4xf32>
  // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
  %r = distributed.DistributedKernel (%in : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%slot_high : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>, %slot_low : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<32xf32>):
    // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
    distributed.DistributedYield (%n : tensor<32xf32>)
  }
}

// -----

// A boundary cast with a device-local factor major to a physical one: export
// couldn't describe it with a tiled sharding either.
module @negative_strided_cast {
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
  // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
  %local = distributed.CastGlobalToLocal %global axes (%group : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
}

// -----

// An anchor with a device-local factor major to a physical one: the lowering
// retypes the anchored tensor by its physical factors only, which would read
// the strided layout as a contiguous one.
module @negative_strided_anchor {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %l2 = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %group = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %local = stablehlo.constant dense<1.0> : tensor<2xf32>
  // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
  %anchored = distributed.AnchorPartitioning %local axes (%group : !axis.factor_group<4>) : tensor<2xf32>
}

// -----

// A call with a device-local factor major to a physical one on its argument:
// its results would be retyped as if the layout were contiguous.
module @negative_strided_call {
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
    %local = stablehlo.constant dense<1.0> : tensor<2xf32>
    // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
    %result = distributed.DistributedCall @callee (%local : tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<2xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<4>)
    distributed.DistributedYield ()
  }) : () -> ()
}

// -----

// A non-splat constant with such a layout would need its literal permuted,
// which the per-device lowering doesn't do. Its kernel is reported for the
// layout as well.
module @negative_constant_reordered {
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
  // expected-error@below {{expected the physical factors of each dimension to be major to its device-local factors}}
  %r = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%slot_local : !axis.factor_group<2>, %slot_held : !axis.factor_group<4>) {
    // expected-error@below {{this constant's literal would have to be permuted}}
    %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }
}

// -----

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

// A registered base-case operator (an fft) shares its kernel with another op: the
// pass doesn't split kernels, so it says so.
module @negative_fft_mixed_kernel {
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
    // expected-error@below {{a registered base-case operator must be alone in its kernel}}
    %t = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    %n = stablehlo.negate %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%n : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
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

// A base-case operator whose own sharding differs from its kernel's: the
// lowering retypes the kernel by its own sharding but builds the operator from
// the operator's, so the two must agree.
module @negative_fft_sharding_differs_from_kernel {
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
    // expected-error@below {{the sharding of this operator differs from its kernel's}}
    %t = stablehlo.fft %arg0, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x8xcomplex<f32>>)
  }
  %out = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<1x8xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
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

// A sharded dense constant Shardy can't slice, nested in a region: the error is
// the one distributed-lower-kernels gives.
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
      // expected-error@below {{can't slice this sharded constant: it is nested in a region}}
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
