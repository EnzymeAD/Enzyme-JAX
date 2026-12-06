// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-per-device-lowering %s

// distributed-per-device-lowering refuses chunk items (distributed.chunk) it
// can't expand. The cases are on a mesh of 2 devices, a 2x8 tensor whose
// dimension 0 the mesh axis holds and whose dimension 1 is a device-local
// digit of 8, as in per_device_lowering_chunks.mlir.

// An item naming a digit a mesh digit holds, which no chunk can take.
module @negative_held_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{'distributed.chunk': digit 0 of dimension 0 of the first output is held by mesh digit 0}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A chunk count the digit's extent doesn't divide, with no digit after it.
module @negative_count_not_dividing {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{digit 0 of dimension 1 of the first output doesn't start 3 chunks: a digit of extent 8 doesn't fit 3 chunks}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// Two items of one run, neither reading the other's tile.
module @negative_not_connected {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  // expected-error @+1 {{this item of run 0 reads no tile of the run's other items}}
  %b = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
  %r2 = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// Two items of one run holding chunk digits that aren't prefixes of one list.
module @negative_not_prefixes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %h_e = distributed.Collective %a : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  // expected-error @+1 {{this item of run 0 holds the chunk digits [4], and another holds [2]: they aren't prefixes of one list}}
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 4>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A consumer whose stage and position put its turn before its producer's.
module @negative_order {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}}
  // expected-error @+1 {{this item's turn comes before the chunk it reads}}
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// An op outside the run reads the first item's tile whole, between two items.
module @negative_reader_between {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{an op between this item and the last item of its run next to it reads the item's tile whole}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %z = stablehlo.abs %a : tensor<1x1xf32>
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A consumer chunks the producer's tile at the minor digit of a split digit.
module @negative_other_place {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %la = distributed.DeviceLocalAxis 2 : <2>
  %fa = axis.factor %la : !distributed.device_local_axis<2><2, 1>
  %major = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lb = distributed.DeviceLocalAxis 4 : <4>
  %fb = axis.factor %lb : !distributed.device_local_axis<4><4, 1>
  %minor = axis.product (%fb : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %split = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %fb : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  // expected-error @+1 {{this item reads operand 0 chunked at another place of its tile than the item of run 0 writing it}}
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %major : !axis.factor_group<2>, %minor : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %split : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// An item reading a tile that isn't at its per-device type.
module @negative_operand_type {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %c = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error @+1 {{'distributed.chunk': operand 0 has type 'tensor<1x1xf32>', not the per-device type 'tensor<1x8xf32>' the item reads it at}}
  %a = distributed.DistributedKernel (%c : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A program mesh marked as a chunk mesh.
module @negative_chunk_mesh {
  func.func @main() {
    return
  }
  // expected-error @+1 {{a program's mesh can't carry distributed.chunk_axis, which marks a kernel's chunk mesh}}
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {distributed.chunk_axis}
}

// -----

// A term kernel whose input holds the chunk digit as a dimension's remainder.
module @negative_remainder_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %a5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %a6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2x2xf32>
  %none = axis.product ()
  %x = distributed.CastGlobalToLocal %g axes (%s1 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<2x2x2x2xf32> -> tensor<1x1x1x2xf32>
  // expected-error @+1 {{a chunk digit on input 0 of the kernel's term is its dimension's remainder, which no slot holds}}
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x2xf32>) <[<dim_partitioning_axes = [[1], [0], [2], []] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], []] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A term kernel whose glue branches off the term's input chain.
module @negative_glue_not_chain {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %a5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %a6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%s1 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) : tensor<2x2x2x2xf32> -> tensor<1x1x1x1xf32>
  // expected-error @+1 {{the kernel's glue isn't a chain on each side of its term}}
  %y:2 = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>, tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %2 = stablehlo.transpose %0, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>, %2 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r2 = distributed.CastLocalToGlobal %y#1 axes (%s1 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
  %r = distributed.CastLocalToGlobal %y#0 axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A term kernel whose glue sharding drops the chunk digit's slot.
module @negative_glue_unlisted {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %a5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %a6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%s1 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) : tensor<2x2x2x2xf32> -> tensor<1x1x1x1xf32>
  // expected-error @+1 {{a sharding of the kernel's glue doesn't list the slot that holds a chunk digit}}
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A finer operand doesn't excuse a same-count operand from an item placed later.
module @negative_order_silenced {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<8><8, 1>
  %local8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f8 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 4>, stage = 0, position = 0}}
  %h_e = distributed.Collective %a : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 4>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %d = distributed.DistributedKernel (%e : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 3}}
  // expected-error @+1 {{this item's turn comes before the chunk it reads}}
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>, %d : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>, %arg2: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg2 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// Local factors 2·3 in 4 chunks: the 3 doesn't give the 2 chunks left, and no digit is recut.
module @negative_digits_2_3_count_4 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 6 : <6>
  %f2 = axis.factor %l6 : !distributed.device_local_axis<6><2, 3>
  %f3 = axis.factor %l6 : !distributed.device_local_axis<6><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 3>)
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 1>)
  %local6 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 3>, %f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x6xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<2x6xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{'distributed.chunk': digit 0 of dimension 1 of the first output doesn't start 4 chunks: a digit of extent 3 doesn't fit the 2 of 4 chunks left}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1xf32> -> tensor<2x6xf32>
}

// -----

// Local factors 2·3 in 3 chunks: the major 2 doesn't give 3.
module @negative_digits_2_3_count_3 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 6 : <6>
  %f2 = axis.factor %l6 : !distributed.device_local_axis<6><2, 3>
  %f3 = axis.factor %l6 : !distributed.device_local_axis<6><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 3>)
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 1>)
  %local6 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 3>, %f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x6xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<2x6xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{doesn't start 3 chunks: a digit of extent 2 doesn't fit 3 chunks}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1xf32> -> tensor<2x6xf32>
}

// -----

// Local factors 3·2 in 2 chunks: the major 3 doesn't give 2.
module @negative_digits_3_2_count_2 {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 6 : <6>
  %f3 = axis.factor %l6 : !distributed.device_local_axis<6><3, 2>
  %f2 = axis.factor %l6 : !distributed.device_local_axis<6><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 2>)
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 1>)
  %local6 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 2>, %f2 : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x6xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<2x6xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{doesn't start 2 chunks: a digit of extent 3 doesn't fit 2 chunks}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1xf32> -> tensor<2x6xf32>
}

// -----

// Local factors 2·2 in 8 chunks: the digits after the place give only 4.
module @negative_too_few_digits {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 4 : <4>
  %fa = axis.factor %l4 : !distributed.device_local_axis<4><2, 2>
  %fb = axis.factor %l4 : !distributed.device_local_axis<4><2, 1>
  %sa = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %sb = axis.product (%fb : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %local4 = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>, %fb : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x4xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local4 : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{doesn't start 8 chunks: the digits give only 4 of 8 chunks}}
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %sa : !axis.factor_group<2>, %sb : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x4xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x4xf32>
    distributed.DistributedYield (%s : tensor<2x4xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local4 : !axis.factor_group<4>) : tensor<1x1xf32> -> tensor<2x4xf32>
}

// -----

// The chunk digits 2·2 follow one another on the output, but the input lists them in the other order, so they aren't one contiguous range of its tile.
module @negative_not_adjacent_on_input {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %li = distributed.DeviceLocalAxis 2 : <2>
  %fi = axis.factor %li : !distributed.device_local_axis<2><2, 1>
  %si = axis.product (%fi : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lj = distributed.DeviceLocalAxis 2 : <2>
  %fj = axis.factor %lj : !distributed.device_local_axis<2><2, 1>
  %sj = axis.product (%fj : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %sj : !axis.factor_group<2>, %si : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  // expected-error @+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: input 0 doesn't hold the chunk digits one after another in its tile, as the first output does}}
  %a = distributed.DistributedKernel (%x : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x2xf32>):
    %t = stablehlo.transpose %arg, dims = [0, 2, 1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    distributed.DistributedYield (%t : tensor<2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<1x1x1xf32> -> tensor<2x2x2xf32>
}

// -----

// The kernel is independent along the first chunk digit but not the second, which a reverse reorders.
module @negative_member_reversed {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %li = distributed.DeviceLocalAxis 2 : <2>
  %fi = axis.factor %li : !distributed.device_local_axis<2><2, 1>
  %si = axis.product (%fi : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lj = distributed.DeviceLocalAxis 2 : <2>
  %fj = axis.factor %lj : !distributed.device_local_axis<2><2, 1>
  %sj = axis.product (%fj : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  // expected-error @+1 {{the kernel isn't an independent chunk along the digit: `stablehlo.reverse`}}
  %a = distributed.DistributedKernel (%x : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x2xf32>):
    %s = stablehlo.reverse %arg, dims = [2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : tensor<2x2x2xf32>
    distributed.DistributedYield (%s : tensor<2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<1x1x1xf32> -> tensor<2x2x2xf32>
}

// -----

// Items at [2] and [3] of one local digit of 6 in one run: their chunk digits aren't prefixes of one list, so 2 and 3 never share a run.
module @negative_unlike_lists {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 6 : <6>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<6><6, 1>
  %local6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x6xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<2x6xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  // expected-error @+1 {{this item of run 0 holds the chunk digits [3], and another holds [2]: they aren't prefixes of one list}}
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1xf32> -> tensor<2x6xf32>
}

// -----

// The chunk digits 2·2 follow one another on the output, but the second input, broadcast along the first of them, holds only the second.
module @negative_input_with_some_digits {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %li = distributed.DeviceLocalAxis 2 : <2>
  %fi = axis.factor %li : !distributed.device_local_axis<2><2, 1>
  %si = axis.product (%fi : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %lj = distributed.DeviceLocalAxis 2 : <2>
  %fj = axis.factor %lj : !distributed.device_local_axis<2><2, 1>
  %sj = axis.product (%fj : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2xf32>
  %h = stablehlo.constant dense<1.0> : tensor<2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<2x2x2xf32> -> tensor<1x1x1xf32>
  %y = distributed.CastGlobalToLocal %h axes (%held : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<2x2xf32> -> tensor<1x1xf32>
  // expected-error @+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: input 1 has only some of the chunk digits}}
  %a = distributed.DistributedKernel (%x : tensor<1x1x1xf32>, %y : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x2x2xf32>, %arg1: tensor<2x2xf32>):
    %b = stablehlo.broadcast_in_dim %arg1, dims = [0, 2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
    %s = stablehlo.add %arg, %b {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : tensor<2x2x2xf32>
    distributed.DistributedYield (%s : tensor<2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %si : !axis.factor_group<2>, %sj : !axis.factor_group<2>) : tensor<1x1x1xf32> -> tensor<2x2x2xf32>
}

// -----


// The chunk digits 2·2 follow one another on the term kernel's output, but its glue swaps them, so the kernel's input lists them in the other order.
module @negative_term_kernel_digits_swapped_on_input {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %a5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %a6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x2x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) : tensor<2x2x2x2xf32> -> tensor<1x1x1x1xf32>
  // expected-error @+1 {{'distributed.chunk': the kernel isn't an independent chunk along the digit: input 0 doesn't hold the chunk digits one after another in its tile, as the first output does}}
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [1], [3], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [0, 1, 3, 2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [3], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 2, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A kernel chunked along a device-local digit of a gather's table rows, which
// the gather reduces over: each chunk would hold a partial sum of the result.
module @negative_gather_reduces_over_chunk {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %local = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %rows = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  %ids = stablehlo.constant dense<3> : tensor<6x1xi32>
  // expected-error @+1 {{the kernel isn't an independent chunk along the digit: `stablehlo.gather` keeps the chunk on no result}}
  %r:2 = distributed.DistributedKernel (%table : tensor<2x4xf32>, %ids : tensor<6x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<2x4xf32>, tensor<6x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<6x1xi32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>} : tensor<8x4xf32>
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<6x1xi32>) -> tensor<6x4xf32>
    distributed.DistributedYield (%n : tensor<8x4xf32>, %g : tensor<6x4xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r#0 axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<2x4xf32> -> tensor<8x4xf32>
}

// -----

// A kernel chunked along a device-local digit of a stack's layers, which a
// one-layer slice reduces over: each chunk would hold a partial sum of the
// layer.
module @negative_slice_reduces_over_chunk {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %local = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %rows = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %none = axis.product ()
  %g_stack = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %stack = distributed.CastGlobalToLocal %g_stack axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<2x4xf32>
  // expected-error @+1 {{the kernel isn't an independent chunk along the digit: `stablehlo.slice` keeps the chunk on no result}}
  %r:2 = distributed.DistributedKernel (%stack : tensor<2x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>
    -> (tensor<2x4xf32>, tensor<1x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>):
    %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>} : tensor<8x4xf32>
    %s = stablehlo.slice %arg0 [3:4, 0:4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>) -> tensor<1x4xf32>
    distributed.DistributedYield (%n : tensor<8x4xf32>, %s : tensor<1x4xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r#0 axes (%rows : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<2x4xf32> -> tensor<8x4xf32>
}

// -----

// A gather that holds its rows is its kernel's term, which communicates over
// them, so its kernel isn't chunked, not even along its edges.
module @negative_gather_term_kernel_chunked {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %local = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %none = axis.product ()
  %g_table = stablehlo.constant dense<1.0> : tensor<8x4xf32>
  %table = distributed.CastGlobalToLocal %g_table axes (%held : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x4xf32> -> tensor<4x4xf32>
  %g_ids = stablehlo.constant dense<3> : tensor<8x1xi32>
  %ids = distributed.CastGlobalToLocal %g_ids axes (%local : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<8x1xi32> -> tensor<4x1xi32>
  // expected-error @+1 {{the kernel isn't an independent chunk along the digit: the kernel's term is a program op whose base case may communicate, which isn't chunked}}
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<4x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<8x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<8x1xi32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%g : tensor<8x4xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%local : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<8x4xf32>
}

