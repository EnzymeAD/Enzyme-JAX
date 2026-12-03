// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false --distributed-manifest-units=unit-plans=fixed -o /dev/null

// distributed-manifest-units checks, before lowering any unit, that every
// chunked kernel and edge carries the digit its distributed.chunk names, and
// a unit's chunked terms against its plan, here its fixed plan. The form is
// the verifier's (chunk_attribute_invalid.mlir).

// ok_ordinary: a negate is an independent chunk along its local digit of 8,
// whose major 2 the chunks take.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @ok_ordinary(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_held: the item names the digit the mesh holds.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_held(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error@+1 {{'distributed.chunk': digit 0 of dimension 0 of the first output is held by mesh digit 0}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_no_digit: the item names a digit the dimension doesn't have.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_no_digit(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error@+1 {{'distributed.chunk': dimension 1 of the first output has no digit 1}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_extents: the chunk digits from the place don't reach the count.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_extents(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error@+1 {{'distributed.chunk': digit 0 of dimension 1 of the first output doesn't start 6 chunks: a digit of extent 8 doesn't fit 6 chunks}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 3>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_order_dependent: a reverse along the digit needs it whole.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_order_dependent(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `stablehlo.reverse`: the chunk digit of input 0 lies on operator axis 1, which is localize}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.reverse %arg, dims = [1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_remainder: dimension 1's slot covers 2 of 8; its remainder of 4 is
// no slot's, so the kernel can't hold it on a chunk axis.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_remainder(%x: tensor<1x4xf32>) -> tensor<1x4xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 2 : <2>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: a chunk digit is the dimension's remainder, which no slot of the kernel holds}}
    %y = distributed.DistributedKernel (%x : tensor<1x4xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x4xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x4xf32>
  }
}

// -----

// negative_device_bound: on a mesh of 2^30 devices, a chunk axis of the
// item's 2 chunks would number more devices than a mesh may.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<1073741824, 1>]
  func.func @negative_device_bound(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<1073741824, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<1073741824, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<1073741824, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  // expected-error@+1 {{'distributed.chunk': digit 0 of dimension 1 of the first output in 2 chunks needs a chunk axis too large for the mesh's devices}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// ok_device_bound_at_count: on a mesh of 2^28 devices, a chunk axis at the
// digit's extent of 8 would number more devices than a mesh may, but one of
// the item's 2 chunks fits: the item is checked at its count.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<268435456, 1>]
  func.func @ok_device_bound_at_count(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<268435456, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<268435456, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<268435456, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// ok_edge: an all-gather of dimension 0 of a 4x4 tensor leaves dimension 1's
// local digit of 4 where it is.
module @ok_edge {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %in0 = axis.getaxis tensor<2x4xf32> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<2x4xf32>, 0> <2, 1>
  %in1 = axis.getaxis tensor<2x4xf32> 1
  %in1_f = axis.factor %in1 : !axis.shape_axis<tensor<2x4xf32>, 1> <4, 1>
  %out0 = axis.getaxis tensor<4x4xf32> 0
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<4x4xf32>, 0> <4, 1>
  %out1 = axis.getaxis tensor<4x4xf32> 1
  %out1_f = axis.factor %out1 : !axis.shape_axis<tensor<4x4xf32>, 1> <4, 1>
  %lhs0 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 0>, 2, 1>)
  %lhs1 = axis.product (%in1_f : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 1>, 4, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 0>, 4, 1>)
  %rhs1 = axis.product (%out1_f : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<2x4xf32>
  %h = distributed.Collective %in : tensor<2x4xf32> on %held : <2> to tensor<4x4xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<4x4xf32>> -> tensor<4x4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<4x4xf32>
}

// -----

// negative_edge_moved: the gathered dimension's output digit is the input's
// held digit and local digit together, which the collective moves.
module @negative_edge_moved {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %in0 = axis.getaxis tensor<2x4xf32> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<2x4xf32>, 0> <2, 1>
  %in1 = axis.getaxis tensor<2x4xf32> 1
  %in1_f = axis.factor %in1 : !axis.shape_axis<tensor<2x4xf32>, 1> <4, 1>
  %out0 = axis.getaxis tensor<4x4xf32> 0
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<4x4xf32>, 0> <4, 1>
  %out1 = axis.getaxis tensor<4x4xf32> 1
  %out1_f = axis.factor %out1 : !axis.shape_axis<tensor<4x4xf32>, 1> <4, 1>
  %lhs0 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 0>, 2, 1>)
  %lhs1 = axis.product (%in1_f : !axis.axis_factor<!axis.shape_axis<tensor<2x4xf32>, 1>, 4, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 0>, 4, 1>)
  %rhs1 = axis.product (%out1_f : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<4>]
  %global = stablehlo.constant dense<1.0> : tensor<4x4xf32>
  %in = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<2x4xf32>
  %h = distributed.Collective %in : tensor<2x4xf32> on %held : <2> to tensor<4x4xf32> on %none : <1> reduces () maps %map : !axis.map
  // expected-error@+1 {{'distributed.chunk': the input doesn't hold every chunk digit unheld at the same place, so the collective moves it}}
  %out = distributed.Await %h {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<4x4xf32>> -> tensor<4x4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<4x4xf32>
}

// -----

// negative_await_no_collective: an Await of a handle no collective made.
module {
  func.func @main(%h: !distributed.asynch_handle<tensor<4x4xf32>>) -> tensor<4x4xf32> {
    // expected-error@+1 {{'distributed.chunk': the Await awaits no distributed.Collective}}
    %out = distributed.Await %h {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<4x4xf32>> -> tensor<4x4xf32>
    return %out : tensor<4x4xf32>
  }
}

// -----

// ok_term_kernel: a dft term kernel of 8 points on a batch of 4, whose batch
// is held by the mesh then a local 2, is an independent chunk along that
// local batch digit.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @ok_term_kernel(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %l0 = distributed.DeviceLocalAxis 8 : <8>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
    %s0 = axis.product (%g0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %f1 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l1 = distributed.DeviceLocalAxis 2 : <2>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l2 = distributed.DeviceLocalAxis 4 : <4>
    %g2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
    %s2 = axis.product (%g2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
    %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>) {
    ^bb0(%arg: tensor<8x4xcomplex<f32>>):
      %t = distributed.Term "dft"(%arg) roles <([i, k])->([j, k]) {i=8, j=8, k=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<8x4xcomplex<f32>>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xcomplex<f32>>
  }
}

// -----

// negative_term_kernel_transformed: the dft's transformed digit is no chunk
// digit.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_term_kernel_transformed(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %l0 = distributed.DeviceLocalAxis 8 : <8>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
    %s0 = axis.product (%g0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %f1 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l1 = distributed.DeviceLocalAxis 2 : <2>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l2 = distributed.DeviceLocalAxis 4 : <4>
    %g2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
    %s2 = axis.product (%g2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `dft`: the chunk digit of output 0 lies on operator axis 1, which is localize}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>) {
    ^bb0(%arg: tensor<8x4xcomplex<f32>>):
      %t = distributed.Term "dft"(%arg) roles <([i, k])->([j, k]) {i=8, j=8, k=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<8x4xcomplex<f32>>)
    } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xcomplex<f32>>
  }
}

// -----

// negative_term_kernel_not_output: the kernel's output holds dimension 1 by
// a local slot of 4 that its term's output doesn't list, so the term can't
// be chunked along it.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_term_kernel_not_output(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %l0 = distributed.DeviceLocalAxis 8 : <8>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
    %s0 = axis.product (%g0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %f1 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l1 = distributed.DeviceLocalAxis 2 : <2>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l2 = distributed.DeviceLocalAxis 4 : <4>
    %g2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
    %s2 = axis.product (%g2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: the kernel's term doesn't output every chunk digit}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>) {
    ^bb0(%arg: tensor<8x4xcomplex<f32>>):
      %t = distributed.Term "dft"(%arg) roles <([i, k])->([j, k]) {i=8, j=8, k=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<8x4xcomplex<f32>>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xcomplex<f32>>
  }
}

// -----

// negative_unit_term_range: the unit's plan has no term 7.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_term_range(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': term 7: the unit's plan has 7 terms}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 7, run = 0, dimension = 3, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_unit_held: term 0's output holds dimension 1 by mesh digit 0.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_held(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': term 0: digit 0 of dimension 1 of the first output is held by mesh digit 0}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_unit_transformed: term 0's dft transforms dimension 0.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_transformed(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': term 0: the `dft` term isn't an independent chunk along the digit: the chunk digit of output 0 lies on operator axis 1, which is localize}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_unit_relayout_moved: relayout term 2 moves the digit of 2 that
// mesh digit 0 held into dimension 1's local digit.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_relayout_moved(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': term 2: the `relayout` term isn't an independent chunk along the digit: the input doesn't hold every chunk digit unheld at the same place, so the collective moves it}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 2, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_body_sharding_rank: the negate's output sharding has one entry for
// a rank-2 result, which nothing else verifies.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_body_sharding_rank(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `stablehlo.negate`'s shardings don't give each operand and result one entry per dimension over the kernel's slots, each slot once, dividing the dimension}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_body_sharding_slot_twice: the negate's argument sharding lists
// slot 0 on both dimensions.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_body_sharding_slot_twice(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `stablehlo.negate`'s shardings don't give each operand and result one entry per dimension over the kernel's slots, each slot once, dividing the dimension}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_body_sharding_indivisible: the negate's argument sharding puts
// slot 1 (8) on dimension 0, of size 4.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_body_sharding_indivisible(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `stablehlo.negate`'s shardings don't give each operand and result one entry per dimension over the kernel's slots, each slot once, dividing the dimension}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// ok_body_sharding_replicated: the negate's argument sharding puts slot 2, a
// replication factor of 8, on dimension 0, of size 4. A replication factor
// partitions nothing, so it needn't divide the dimension.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @ok_body_sharding_replicated(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %rep8 = distributed.ReplicationAxis 8 : !distributed.replication_axis<8>
    %r8 = axis.factor %rep8 : !distributed.replication_axis<8><8, 1>
    %s2 = axis.product (%r8 : !axis.axis_factor<!distributed.replication_axis<8>, 8, 1>)
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>):
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 2], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}

// -----

// negative_term_kernel_no_argument_shardings: the term declares its output
// sharding but not its argument's, so its assignment can't be read.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @negative_term_kernel_no_argument_shardings(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %l0 = distributed.DeviceLocalAxis 8 : <8>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
    %s0 = axis.product (%g0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    %f1 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l1 = distributed.DeviceLocalAxis 2 : <2>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
    %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l2 = distributed.DeviceLocalAxis 4 : <4>
    %g2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
    %s2 = axis.product (%g2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
    // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `distributed.Term` has no distributed.argument_shardings and distributed.output_shardings to read the chunk from}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>) {
    ^bb0(%arg: tensor<8x4xcomplex<f32>>):
      %t = distributed.Term "dft"(%arg) roles <([i, k])->([j, k]) {i=8, j=8, k=4}> {distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<8x4xcomplex<f32>>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xcomplex<f32>>
  }
}

// -----

// negative_unit_no_dimension: the item names dimension 9, but term 0's output
// has rank 4.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_no_dimension(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  // expected-error@+1 {{'distributed.chunk': term 0: the first output has no dimension 9}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 9, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_unit_identity_relayout: with the fft's output held, its first
// relayout (term 2) moves nothing, so it builds no edge and has no rollout
// event to have been chunked.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_unit_identity_relayout(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  // expected-error@+1 {{'distributed.chunk': term 2: the relayout moves nothing, so it lowers to no edge that could be chunked}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 2, run = 2, dimension = 2, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}]}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// negative_composite_effects: a composite declares no effects, though its
// decomposition prints, so the kernel is refused as if it had them.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func private @effect(%a: tensor<f32>) -> tensor<f32> {
    %0 = stablehlo.custom_call @print(%a) {has_side_effect = true} : (tensor<f32>) -> tensor<f32>
    return %0 : tensor<f32>
  }
  func.func @negative_composite_effects(%x: tensor<1x1xf32>, %s: tensor<f32>) -> tensor<1x1xf32> {
    %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
    %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
    %l0 = distributed.DeviceLocalAxis 2 : <2>
    %g0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
    %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %g0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
    %l1 = distributed.DeviceLocalAxis 8 : <8>
    %g1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
    %s1 = axis.product (%g1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
    // expected-error@+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: `stablehlo.composite` may have memory effects that every chunk would repeat}}
    %y = distributed.DistributedKernel (%x : tensor<1x1xf32>, %s : tensor<f32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>) {
    ^bb0(%arg: tensor<4x8xf32>, %sc: tensor<f32>):
      %c = stablehlo.composite "my.effect" %sc {decomposition = @effect, distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<f32>) -> tensor<f32>
      %r = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<4x8xf32>
      distributed.DistributedYield (%r : tensor<4x8xf32>)
    } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
    return %y : tensor<1x1xf32>
  }
}
