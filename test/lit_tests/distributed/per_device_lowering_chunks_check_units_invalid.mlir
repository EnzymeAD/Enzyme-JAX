// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=chunk-count" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COUNT
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=chunk-swap" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SWAP
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=chunk-partition" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTITION
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false "--distributed-per-device-lowering=check-lowered-units=true mutate-lowered-units=chunk-late-edge" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LATE

// check-lowered-units catches a chunked item lowered unlike its sub-events,
// shown by breaking what it compares (mutate-lowered-units): a forgotten copy,
// copies out of chunk-major order, a copy reading another chunk's partition
// id, and an edge copy emitted later than its input allows.

// A run through an edge (as in per_device_lowering_chunks.mlir), emitted as
// kernel 0, edge 0, kernel 1, edge 1 before the consumer: the late edge moves
// edge copy 0 past kernel copy 1, keeping the edge's copies in order.
// COUNT: error: check-lowered-units: the chunk item of run 0 at stage 0, position 0 is not lowered as its sub-events: it is lowered as 1 copies, priced as 2 sub-events
// LATE: error: check-lowered-units: the copies of run 0 are not in chunk-major order: chunk 1 of the chunk item of run 0 at stage 0, position 0 is emitted where chunk-major order puts chunk 0 of the chunk item of run 0 at stage 0, position 1
module @through {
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
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}


// -----

// A kernel whose iota reads its copy's partition id: copy 0 given copy 1's,
// or emitted after copy 1 (the swap).
// SWAP: error: check-lowered-units: the copies of run 0 are not in chunk-major order: chunk 1 of the chunk item of run 0 at stage 0, position 0 is emitted where chunk-major order puts chunk 0 of the chunk item of run 0 at stage 0, position 0
// PARTITION: error: check-lowered-units: the chunk item of run 0 at stage 0, position 0 is not lowered as its sub-events: chunk 0 doesn't read the partition id id * 2 + 0
module @ordinary_kernel_iota {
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
  %whole = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<4>) : tensor<8xf32> -> tensor<2xf32>
  %r = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<8xf32>):
    %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%s : tensor<8xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}

