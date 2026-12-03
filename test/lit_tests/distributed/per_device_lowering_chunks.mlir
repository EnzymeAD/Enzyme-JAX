// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s --implicit-check-not="distributed.chunk ="
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering --distributed-fuse-collectives %s | FileCheck %s --check-prefix=FUSE
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error

// distributed-per-device-lowering expands the items of a chunk run
// (distributed.chunk) into one copy per chunk:
// - a kernel's copies are local kernels of one text, each taking the
//   partition id `id·k + j` as its last operand;
// - an edge's copies are collectives at the chunk's payload;
// - a tile entering the run is split by one slice kernel per chunk, placed
//   before its first reader, and a tile leaving it is joined by one
//   concatenate kernel after its last chunk;
// - within a stage the kernels go chunk-major, and each collective directly
//   after what it reads.
// No chunk attribute is left. check-lowered-units (the CHECKED run) finds
// every case's copies lowered as its sub-events.
// CHECKED-COUNT-29: (S) {{[1-9][0-9]*}} chunk-items-checked
//
// Every case is on a mesh of 2 devices. Most chain kernels adding or
// multiplying a tensor by itself and an all-gather edge. The tensor is 2x8;
// dimension 0 is held by the mesh axis (gathered by the edge), and dimension 1
// is one device-local digit of 8, on which the chunks are taken: the device's
// tile is 1x8 before the edge and 2x8 after it, and a chunk of 2 is 1x4 or
// 2x4. The cases from @ordinary_kernel_two_factors on take chunks over
// several chunk digits (ChunkAttribute.h) and say their own shapes.

// A Shardy-lowered kernel with an iota along the chunk digit, a local 2 between the mesh digit and a remainder.
// Each copy takes the partition id id * 2 + j; its iota's offset is 4 * device + 2 * chunk.
// CHECK-LABEL: module @ordinary_kernel_iota
// CHECK: stablehlo.slice %{{.*}} [0:2]
// CHECK: %[[ID0:.*]] = stablehlo.partition_id
// CHECK-NEXT: %[[K0:.*]] = stablehlo.constant dense<2> : tensor<ui32>
// CHECK-NEXT: %[[SCALED0:.*]] = stablehlo.multiply %[[ID0]], %[[K0]]
// CHECK-NEXT: %[[J0:.*]] = stablehlo.constant dense<0> : tensor<ui32>
// CHECK-NEXT: %[[COPY0:.*]] = stablehlo.add %[[SCALED0]], %[[J0]]
// CHECK-NEXT: distributed.DistributedKernel (%{{.*}} : tensor<2xf32>, %[[COPY0]] : tensor<ui32>)
// CHECK: %[[STRIDE:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %{{.*}}, %[[STRIDE]] : tensor<i64>
// CHECK-NEXT: %[[DEVICE:.*]] = stablehlo.remainder %[[QUOTIENT]], %{{.*}} : tensor<i64>
// CHECK: %[[UNIT:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[CHUNKQ:.*]] = stablehlo.divide %{{.*}}, %[[UNIT]] : tensor<i64>
// CHECK-NEXT: %[[CHUNK:.*]] = stablehlo.remainder %[[CHUNKQ]], %{{.*}} : tensor<i64>
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[DEVICE]], %[[FOUR]]
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[CHUNK]], %[[TWO]]
// CHECK: stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK: stablehlo.slice %{{.*}} [2:4]
// CHECK: %[[ID1:.*]] = stablehlo.partition_id
// CHECK-NEXT: %[[K1:.*]] = stablehlo.constant dense<2> : tensor<ui32>
// CHECK-NEXT: %[[SCALED1:.*]] = stablehlo.multiply %[[ID1]], %[[K1]]
// CHECK-NEXT: %[[J1:.*]] = stablehlo.constant dense<1> : tensor<ui32>
// CHECK-NEXT: %[[COPY1:.*]] = stablehlo.add %[[SCALED1]], %[[J1]]
// CHECK-NEXT: distributed.DistributedKernel (%{{.*}} : tensor<2xf32>, %[[COPY1]] : tensor<ui32>)
// CHECK: stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK: stablehlo.concatenate {{.*}} -> tensor<4xf32>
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

// -----

// An edge in 2 chunks of the local digit of 8: a slice before each chunk's all-gather, one join.
// CHECK-LABEL: module @edge_collective
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:4]
// CHECK: distributed.Collective %{{.*}} : tensor<1x4xf32> on {{.*}} to tensor<2x4xf32>
// CHECK: stablehlo.slice %{{.*}} [0:1, 4:8]
// CHECK: distributed.Collective %{{.*}} : tensor<1x4xf32> on {{.*}} to tensor<2x4xf32>
// CHECK: %[[JOIN:.*]] = distributed.DistributedKernel
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, dim = 1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x8xf32>
// CHECK: distributed.CastLocalToGlobal %[[JOIN]]
module @edge_collective {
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
  %h_e = distributed.Collective %x : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// The edge's consumer in a later stage: both all-gathers first, then the consumer's copies.
// CHECK-LABEL: module @consumer_side
// CHECK: distributed.Collective
// CHECK: %[[FIRST:.*]] = distributed.Await
// CHECK: distributed.Collective
// CHECK: %[[SECOND:.*]] = distributed.Await
// CHECK: distributed.DistributedKernel (%[[FIRST]] : tensor<2x4xf32>)
// CHECK: distributed.DistributedKernel (%[[SECOND]] : tensor<2x4xf32>)
// CHECK: stablehlo.concatenate
module @consumer_side {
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
  %h_e = distributed.Collective %x : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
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

// Two kernels and the edge in one stage: chunk-major order, each all-gather right after its kernel.
// CHECK-LABEL: module @producer_side_two_items
// CHECK: stablehlo.add
// CHECK: stablehlo.multiply
// CHECK: distributed.Collective
// CHECK: stablehlo.add
// CHECK: stablehlo.multiply
// CHECK: distributed.Collective
// CHECK: stablehlo.concatenate
module @producer_side_two_items {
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
  %a2 = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}}
  %h_e = distributed.Collective %a2 : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A run through the edge, the consumer in stage 1: no join or split between the items.
// CHECK-LABEL: module @through
// CHECK: stablehlo.add %{{.*}} : tensor<1x4xf32>
// CHECK: distributed.Collective
// CHECK: stablehlo.add %{{.*}} : tensor<1x4xf32>
// CHECK: distributed.Collective
// CHECK-NOT: stablehlo.concatenate
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.concatenate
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

// Neighbours holding different prefixes of the chunk digits [2, 4]: partial joins of 4 chunks, in order.
// CHECK-LABEL: module @mixed_prefixes
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E0:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E1:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E2:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E3:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E4:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E5:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E6:.*]] = distributed.Await
// CHECK: distributed.Collective %{{.*}} : tensor<1x1xf32> on {{.*}} to tensor<2x1xf32>
// CHECK-NEXT: %[[E7:.*]] = distributed.Await
// CHECK: distributed.DistributedKernel (%[[E0]] : tensor<2x1xf32>, %[[E1]] : tensor<2x1xf32>, %[[E2]] : tensor<2x1xf32>, %[[E3]] : tensor<2x1xf32>)
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, dim = 1 : {{.*}} -> tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: distributed.DistributedKernel (%[[E4]] : tensor<2x1xf32>, %[[E5]] : tensor<2x1xf32>, %[[E6]] : tensor<2x1xf32>, %[[E7]] : tensor<2x1xf32>)
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, dim = 1 : (tensor<2x4xf32>, tensor<2x4xf32>) -> tensor<2x8xf32>
module @mixed_prefixes {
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

// The same three items in one stage: the consumer's chunk waits for the 4 finer chunks it reads.
// CHECK-LABEL: module @mixed_prefixes_same_stage
// CHECK-COUNT-4: distributed.Collective %{{.*}} : tensor<1x1xf32>
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, dim = 1 : {{.*}} -> tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<1x1xf32>
// CHECK-COUNT-4: distributed.Collective %{{.*}} : tensor<1x1xf32>
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, dim = 1 : {{.*}} -> tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
module @mixed_prefixes_same_stage {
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
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A waiting copy's reader at its count waits behind it: A(8), edge(8), B(2), C(2) in one stage.
// CHECK-LABEL: module @coarse_chain
// CHECK-COUNT-4: distributed.Collective %{{.*}} : tensor<1x1xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<1x1xf32>
module @coarse_chain {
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
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}}
  %c = distributed.DistributedKernel (%b : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 3}}
  %r = distributed.CastLocalToGlobal %c axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A finer reader of a waiting copy: A(8), edge(8), B(2), C(8) in one stage; C's first 4 chunks slice B's first.
// CHECK-LABEL: module @refine_chain
// CHECK-COUNT-4: distributed.Collective %{{.*}} : tensor<1x1xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<2x4xf32>
// CHECK-COUNT-4: stablehlo.add %{{.*}} : tensor<2x1xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<1x1xf32>
module @refine_chain {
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
  %b = distributed.DistributedKernel (%e : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}}
  %c = distributed.DistributedKernel (%b : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 4>, stage = 0, position = 3}}
  %r = distributed.CastLocalToGlobal %c axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A consumer in 8 chunks of a producer in 2: each of the consumer's chunks slices a producer chunk.
// CHECK-LABEL: module @partial_split
// CHECK: %[[A0:.*]] = distributed.DistributedKernel ({{.*}} : tensor<1x4xf32>)
// CHECK: %[[A1:.*]] = distributed.DistributedKernel ({{.*}} : tensor<1x4xf32>)
// CHECK: distributed.DistributedKernel (%[[A0]] : tensor<1x4xf32>)
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:1] : (tensor<1x4xf32>) -> tensor<1x1xf32>
// CHECK: distributed.DistributedKernel (%[[A0]] : tensor<1x4xf32>)
// CHECK: stablehlo.slice %{{.*}} [0:1, 1:2] : (tensor<1x4xf32>) -> tensor<1x1xf32>
// CHECK: distributed.DistributedKernel (%[[A0]] : tensor<1x4xf32>)
// CHECK: stablehlo.slice %{{.*}} [0:1, 2:3] : (tensor<1x4xf32>) -> tensor<1x1xf32>
// CHECK: distributed.DistributedKernel (%[[A0]] : tensor<1x4xf32>)
// CHECK: stablehlo.slice %{{.*}} [0:1, 3:4] : (tensor<1x4xf32>) -> tensor<1x1xf32>
// CHECK: distributed.DistributedKernel (%[[A1]] : tensor<1x4xf32>)
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:1] : (tensor<1x4xf32>) -> tensor<1x1xf32>
// CHECK: stablehlo.concatenate {{.*}} -> tensor<1x8xf32>
module @partial_split {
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
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 4>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A chunk digit below another local digit of its dimension, the 4 under a 2: each chunk is a slice of 2 blocks.
// CHECK-LABEL: module @outer_blocks
// CHECK: stablehlo.reshape %{{.*}} : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
// CHECK-NEXT: stablehlo.slice %{{.*}} [0:1, 0:2, 0:2]
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x2x2xf32>) -> tensor<1x4xf32>
// CHECK: stablehlo.reshape %{{.*}} : (tensor<1x8xf32>) -> tensor<1x2x4xf32>
// CHECK-NEXT: stablehlo.slice %{{.*}} [0:1, 0:2, 2:4]
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x2x2xf32>) -> tensor<1x4xf32>
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, dim = 2 : (tensor<1x2x2xf32>, tensor<1x2x2xf32>) -> tensor<1x2x4xf32>
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x2x4xf32>) -> tensor<1x8xf32>
module @outer_blocks {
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
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %major : !axis.factor_group<2>, %minor : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 1, extents = array<i64: 2>, stage = 0, position = 0}}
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

// A kernel's tile read chunk by chunk by the edge and whole by two casts: both read one join.
// CHECK-LABEL: module @fan_out_join
// CHECK: distributed.Collective
// CHECK: distributed.Collective
// CHECK: %[[JOIN:.*]] = distributed.DistributedKernel (%{{.*}} : tensor<1x4xf32>, %{{.*}} : tensor<1x4xf32>)
// CHECK: stablehlo.concatenate {{.*}} : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x8xf32>
// CHECK-NOT: (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x8xf32>
// CHECK: distributed.CastLocalToGlobal %[[JOIN]]
// CHECK: distributed.CastLocalToGlobal %[[JOIN]]
module @fan_out_join {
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
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
  %r2 = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
  %r3 = distributed.CastLocalToGlobal %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// Two items of one run with a kernel outside the run between them.
// CHECK-LABEL: module @apart
// CHECK: %[[FIRST:.*]] = distributed.DistributedKernel ({{.*}} : tensor<1x4xf32>)
// CHECK: stablehlo.add
// CHECK: %[[SECOND:.*]] = distributed.DistributedKernel ({{.*}} : tensor<1x4xf32>)
// CHECK: stablehlo.add
// CHECK-NOT: stablehlo.concatenate
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x8xf32>)
// CHECK: distributed.DistributedKernel (%[[FIRST]] : tensor<1x4xf32>)
// CHECK: distributed.DistributedKernel (%[[SECOND]] : tensor<1x4xf32>)
// CHECK: stablehlo.concatenate
module @apart {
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
  %m = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  }
  %a2 = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %a2 axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
  %r2 = distributed.CastLocalToGlobal %m axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// The run through the edge with anchors around the edge: the anchors pass the chunks through.
// CHECK-LABEL: module @through_anchors
// CHECK-NOT: distributed.AnchorPartitioning
// CHECK-NOT: stablehlo.concatenate
// CHECK: distributed.Collective
// CHECK-NOT: distributed.AnchorPartitioning
// CHECK-NOT: stablehlo.concatenate
// CHECK: distributed.Collective
// CHECK-NOT: distributed.AnchorPartitioning
// CHECK: stablehlo.concatenate
module @through_anchors {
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
  %ai = distributed.AnchorPartitioning %a axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32>
  %h_e = distributed.Collective %ai : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %eo = distributed.AnchorPartitioning %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32>
  %b = distributed.DistributedKernel (%eo : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}}
  %r = distributed.CastLocalToGlobal %b axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A term kernel chunked along its batch digit, which its input and output hold on different slots.
// Each chunk has its own all-gather.
// CHECK-LABEL: module @held_swap_batch
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 0:2, 0:1]
// CHECK: distributed.Collective %{{.*}} : tensor<1x2x2x1xf32> on {{.*}} to tensor<1x2x2x1x2xf32>
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 0:2, 1:2]
// CHECK: distributed.Collective %{{.*}} : tensor<1x2x2x1xf32> on {{.*}} to tensor<1x2x2x1x2xf32>
// CHECK-NOT: distributed.Collective
// CHECK: stablehlo.concatenate {{.*}} dim = 3
module @held_swap_batch {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A term kernel chunked along its two minor digits, held as its input's last two dimensions.
// Each chunk slices one of the four, and has its own all-gather.
// CHECK-LABEL: module @held_swap_two_digits
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 0:1] : (tensor<2x1x4xf32>) -> tensor<2x1x1xf32>
// CHECK: distributed.Collective %{{.*}} : tensor<1x2x1x1xf32> on {{.*}} to tensor<1x2x1x1x2xf32>
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 1:2] : (tensor<2x1x4xf32>) -> tensor<2x1x1xf32>
// CHECK: distributed.Collective
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 2:3] : (tensor<2x1x4xf32>) -> tensor<2x1x1xf32>
// CHECK: distributed.Collective
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 3:4] : (tensor<2x1x4xf32>) -> tensor<2x1x1xf32>
// CHECK: distributed.Collective
// CHECK-NOT: distributed.Collective
// CHECK: stablehlo.concatenate {{.*}} dim = 2 : {{.*}} -> tensor<1x2x4xf32>
module @held_swap_two_digits {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 2, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// A term kernel chunked along its digits of 3 and 2, which its input holds as
// its last two dimensions: six chunks, each slicing one of the merged 6.
// Copy j reads the partition id id * 6 + j.
// CHECK-LABEL: module @term_kernel_group_6
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 0:1] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: %[[ID:.*]] = stablehlo.partition_id : tensor<ui32>
// CHECK-NEXT: %[[K:.*]] = stablehlo.constant dense<6> : tensor<ui32>
// CHECK-NEXT: %[[BASE:.*]] = stablehlo.multiply %[[ID]], %[[K]] : tensor<ui32>
// CHECK-NEXT: %[[J:.*]] = stablehlo.constant dense<0> : tensor<ui32>
// CHECK-NEXT: stablehlo.add %[[BASE]], %[[J]] : tensor<ui32>
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 1:2] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: stablehlo.constant dense<1> : tensor<ui32>
// CHECK-NEXT: stablehlo.add
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 2:3] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: stablehlo.constant dense<2> : tensor<ui32>
// CHECK-NEXT: stablehlo.add
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 3:4] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: stablehlo.constant dense<3> : tensor<ui32>
// CHECK-NEXT: stablehlo.add
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 4:5] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: stablehlo.constant dense<4> : tensor<ui32>
// CHECK-NEXT: stablehlo.add
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:1, 5:6] : (tensor<2x1x6xf32>) -> tensor<2x1x1xf32>
// CHECK: stablehlo.constant dense<5> : tensor<ui32>
// CHECK-NEXT: stablehlo.add
// CHECK: stablehlo.concatenate {{.*}} dim = 2 : {{.*}} -> tensor<1x2x6xf32>
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x2x6xf32>) -> tensor<1x2x3x2xf32>
module @term_kernel_group_6 {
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
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %a5 = distributed.DeviceLocalAxis 3 : <3>
  %f5 = axis.factor %a5 : !distributed.device_local_axis<3><3, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %a6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x3x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%s1 : !axis.factor_group<2>, %s0 : !axis.factor_group<2>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<2>) : tensor<2x2x3x2xf32> -> tensor<1x1x1x1xf32>
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<3>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x3x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x3x2xf32>) -> tensor<2x2x3x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=3, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x3x2xf32>) -> tensor<2x2x3x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x3x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 2, digit = 0, extents = array<i64: 3, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<3>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x3x2xf32>
}

// -----

// A term kernel chunked along its three local digits, which its input holds one after another around the held one.
// The input is cut as 8 chunks of one element, each with its own all-gather.
// CHECK-LABEL: module @held_swap_three_digits
// CHECK: stablehlo.slice %{{.*}} [0:1] : (tensor<8xf32>) -> tensor<1xf32>
// CHECK: distributed.Collective
// CHECK: stablehlo.slice %{{.*}} [1:2] : (tensor<8xf32>) -> tensor<1xf32>
// CHECK: stablehlo.slice %{{.*}} [7:8] : (tensor<8xf32>) -> tensor<1xf32>
// CHECK: distributed.Collective
// CHECK-NOT: distributed.Collective
// CHECK: stablehlo.concatenate {{.*}} -> tensor<1x8xf32>
module @held_swap_three_digits {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1x1x1xf32>) <[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<2x2x2x2xf32>):
    %0 = stablehlo.transpose %arg1, dims = [1, 0, 2, 3] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %1 = distributed.Term "srt_swap"(%0) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4], [5], [6]] : unreduced_axes = []>]>} : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%1 : tensor<2x2x2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2, 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>) : tensor<1x1x1x1xf32> -> tensor<2x2x2x2xf32>
}

// -----

// Two chained edges chunked alike: fused per chunk by distributed-fuse-collectives.
// CHECK-LABEL: module @chained_edges
// CHECK: distributed.Collective %{{.*}} : tensor<1x4xf32> {{.*}} to tensor<2x4xf32>
// CHECK: distributed.Collective %{{.*}} : tensor<2x4xf32> {{.*}} to tensor<1x4xf32>
// CHECK: distributed.Collective %{{.*}} : tensor<1x4xf32> {{.*}} to tensor<2x4xf32>
// CHECK: distributed.Collective %{{.*}} : tensor<2x4xf32> {{.*}} to tensor<1x4xf32>
// FUSE-LABEL: module @chained_edges
// FUSE-COUNT-2: distributed.Collective %{{.*}} : tensor<1x4xf32> {{.*}} to tensor<1x4xf32>
// FUSE-NOT: distributed.Collective
module @chained_edges {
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
  %map_back = axis.map %mesh_out to %mesh_in : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %h_e = distributed.Collective %x : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %ea = distributed.AnchorPartitioning %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32>
  %h_f = distributed.Collective %ea : tensor<1x1xf32> on %mesh_out : <16> to tensor<1x1xf32> on %mesh_in : <16> reduces () maps %map_back : !axis.map
  %f = distributed.Await %h_f {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %f axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A test_shift term kernel chunked along its local dimension 1. The chunk
// mesh numbers devices 0 to 3, but each copy's permute names the real mesh's
// two devices, so the two copies are the same op on channels of their own.
// CHECK-LABEL: module @shift_chunked
// CHECK: "stablehlo.collective_permute"{{.*}}handle = [[FIRST:[0-9]+]],
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]> : tensor<2x2xi64>
// CHECK: "stablehlo.collective_permute"
// CHECK-NOT: handle = [[FIRST]],
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]> : tensor<2x2xi64>
// CHECK-NOT: "stablehlo.collective_permute"
// CHECK: stablehlo.concatenate {{.*}} dim = 1
module @shift_chunked {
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
  %rows = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<4x2xf32>
  %x = distributed.CastGlobalToLocal %g axes (%rows : !axis.factor_group<4>, %s2 : !axis.factor_group<2>) : tensor<4x2xf32> -> tensor<1x1xf32>
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<4x2xf32>):
    %1 = distributed.Term "test_shift"(%arg1) roles <([i, j])->([i, j]) {i=4, j=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    distributed.DistributedYield (%1 : tensor<4x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%rows : !axis.factor_group<4>, %s2 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<4x2xf32>
}

// -----

// The transpose before a chunked test_shift folds into each copy's first run,
// which exports the transposed tile to the run after the permute. A chunk's
// tile is one column wide, so the transpose is a reshape there.
// check-lowered-units compares each copy with its sub-event, priced without
// the glue, through the run's translated reads.
// CHECK-LABEL: module @shift_glue_chunked
// CHECK: %[[GLUED:.*]]:2 = distributed.DistributedKernel
// CHECK: stablehlo.reshape
// CHECK: "stablehlo.collective_permute"(%[[GLUED]]#1)
// CHECK-NEXT: distributed.DistributedKernel (%[[GLUED]]#0 : tensor<2x1xf32>)
// CHECK-NOT: stablehlo.transpose
module @shift_glue_chunked {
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
  %rows = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x4xf32>
  %x = distributed.CastGlobalToLocal %g axes (%s2 : !axis.factor_group<2>, %rows : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<1x1xf32>
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x4xf32>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %1 = distributed.Term "test_shift"(%0) roles <([i, j])->([i, j]) {i=4, j=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    distributed.DistributedYield (%1 : tensor<4x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %r = distributed.CastLocalToGlobal %y axes (%rows : !axis.factor_group<4>, %s2 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<4x2xf32>
}

// -----

// A stencil with its data's top digit held, chunked along its batch digit,
// with a transpose before its data: each copy folds the transpose into its
// first run and exchanges its halos in one permute over the mesh digit,
// which the chunk digit takes no part in. check-lowered-units compares both
// copies with their sub-event.
// CHECK-LABEL: module @stencil_glue_chunked
// CHECK-COUNT-2: "stablehlo.collective_permute"({{.*}}source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]>
// CHECK-NOT: "stablehlo.collective_permute"
// CHECK-NOT: distributed.Collective
module @stencil_glue_chunked {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() {
    return
  }
  %g = stablehlo.constant dense<1.0> : tensor<2x16xf32>
  %w = stablehlo.constant dense<1.0> : tensor<3xf32>
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<8> <8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3> <3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<8> <8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2> <2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %out = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s4 : !axis.factor_group<2>, %in : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %w axes (%s2 : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<8>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
    %t = distributed.Term "stencil"(%0, %arg1) roles <([i, k], [j])->([i, k]) {i=16, j=3, k=2}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<16>, %s4 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
}

// -----

// An ordinary kernel whose local 8 is two slot factors, 2·4, in 4 chunks: the 2 whole and the major 2 of the 4.
// Copy j reads the partition id id * 4 + j; the chunk axis decodes the 2 at stride 2 and the major 2 of the 4 at stride 1, and its iota's offset is 4 * c0 + 2 * c1.
// CHECK-LABEL: module @ordinary_kernel_two_factors
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2] : (tensor<1x8xf32>) -> tensor<1x2xf32>
// CHECK: %[[K:.*]] = stablehlo.constant dense<4> : tensor<ui32>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %[[K]] : tensor<ui32>
// CHECK: %[[DS:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.divide %[[ID:.*]], %[[DS]] : tensor<i64>
// CHECK-NEXT: stablehlo.remainder
// CHECK-NEXT: %[[S0:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[E0:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[Q0:.*]] = stablehlo.divide %[[ID]], %[[S0]] : tensor<i64>
// CHECK-NEXT: %[[C0:.*]] = stablehlo.remainder %[[Q0]], %[[E0]] : tensor<i64>
// CHECK-NEXT: %[[S1:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT: %[[E1:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: %[[Q1:.*]] = stablehlo.divide %[[ID]], %[[S1]] : tensor<i64>
// CHECK-NEXT: %[[C1:.*]] = stablehlo.remainder %[[Q1]], %[[E1]] : tensor<i64>
// CHECK: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[C0]], %[[FOUR]]
// CHECK: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-NEXT: stablehlo.multiply %[[C1]], %[[TWO]]
// CHECK: stablehlo.slice %{{.*}} [0:1, 2:4]
// CHECK: stablehlo.slice %{{.*}} [0:1, 4:6]
// CHECK: stablehlo.slice %{{.*}} [0:1, 6:8]
// CHECK: stablehlo.concatenate {{.*}} dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x8xf32>
module @ordinary_kernel_two_factors {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l8 : !distributed.device_local_axis<8><2, 4>
  %f4 = axis.factor %l8 : !distributed.device_local_axis<8><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>)
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 1>)
  %local8 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>, %f4 : !axis.axis_factor<!distributed.device_local_axis<8>, 4, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %c = stablehlo.iota dim = 1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// An ordinary kernel whose local digit of 6 runs in 3 chunks, each keeping 2.
// CHECK-LABEL: module @ordinary_kernel_count_3
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2] : (tensor<1x6xf32>) -> tensor<1x2xf32>
// CHECK: %[[K:.*]] = stablehlo.constant dense<3> : tensor<ui32>
// CHECK-NEXT: stablehlo.multiply %{{.*}}, %[[K]] : tensor<ui32>
// CHECK: stablehlo.iota dim = 1 : tensor<1x2xi64>
// CHECK: stablehlo.slice %{{.*}} [0:1, 2:4]
// CHECK: stablehlo.slice %{{.*}} [0:1, 4:6]
// CHECK: stablehlo.concatenate {{.*}} dim = 1 : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x6xf32>
module @ordinary_kernel_count_3 {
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
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<2x6xf32>):
    %c = stablehlo.iota dim = 1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x6xf32>
    distributed.DistributedYield (%s : tensor<2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%held : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1xf32> -> tensor<2x6xf32>
}

// -----

// Local digits 2 and 6 in two dimensions, in 4 chunks: the 2 whole and the major 2 of the 6, each chunk keeping 3.
// Each split and the join go through one reshape merging the two dimensions.
// CHECK-LABEL: module @uneven_digit
// CHECK: stablehlo.reshape %{{.*}} : (tensor<1x2x6xf32>) -> tensor<1x12xf32>
// CHECK-NEXT: stablehlo.slice %{{.*}} [0:1, 0:3]
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x3xf32>) -> tensor<1x1x3xf32>
// CHECK: stablehlo.add %{{.*}} : tensor<1x1x3xf32>
// CHECK: stablehlo.slice %{{.*}} [0:1, 3:6]
// CHECK: stablehlo.slice %{{.*}} [0:1, 6:9]
// CHECK: stablehlo.slice %{{.*}} [0:1, 9:12]
// CHECK: stablehlo.concatenate {{.*}} dim = 1 : (tensor<1x3xf32>, tensor<1x3xf32>, tensor<1x3xf32>, tensor<1x3xf32>) -> tensor<1x12xf32>
// CHECK-NEXT: stablehlo.reshape %{{.*}} : (tensor<1x12xf32>) -> tensor<1x2x6xf32>
module @uneven_digit {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %local2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 6 : <6>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<6><6, 1>
  %local6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x2x6xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local2 : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<2x2x6xf32> -> tensor<1x1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local2 : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<2x2x6xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : tensor<2x2x6xf32>
    distributed.DistributedYield (%s : tensor<2x2x6xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%held : !axis.factor_group<2>, %local2 : !axis.factor_group<2>, %local6 : !axis.factor_group<6>) : tensor<1x1x1xf32> -> tensor<2x2x6xf32>
}

// -----

// Local factors 3·4, one item at [3, 2] and the next at [3]: the second reads each of its chunks through a partial join of two.
// CHECK-LABEL: module @mixed_counts_one_run
// CHECK-COUNT-6: stablehlo.add %{{.*}} : tensor<1x2xf32>
// CHECK: stablehlo.concatenate {{.*}} : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
// CHECK: stablehlo.multiply %{{.*}} : tensor<1x4xf32>
// CHECK: stablehlo.concatenate {{.*}} : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
// CHECK: stablehlo.multiply %{{.*}} : tensor<1x4xf32>
// CHECK: stablehlo.concatenate {{.*}} : (tensor<1x2xf32>, tensor<1x2xf32>) -> tensor<1x4xf32>
// CHECK: stablehlo.multiply %{{.*}} : tensor<1x4xf32>
// CHECK: stablehlo.concatenate {{.*}} : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<1x12xf32>
module @mixed_counts_one_run {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %fp = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %held = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l12 = distributed.DeviceLocalAxis 12 : <12>
  %f3 = axis.factor %l12 : !distributed.device_local_axis<12><3, 4>
  %f4 = axis.factor %l12 : !distributed.device_local_axis<12><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<12>, 3, 4>)
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<12>, 4, 1>)
  %local12 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<12>, 3, 4>, %f4 : !axis.axis_factor<!distributed.device_local_axis<12>, 4, 1>)
  %g = stablehlo.constant dense<1.0> : tensor<2x12xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local12 : !axis.factor_group<12>) : tensor<2x12xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x12xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x12xf32>
    distributed.DistributedYield (%s : tensor<2x12xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3, 2>, stage = 0, position = 0}}
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<2x12xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2]] : unreduced_axes = []>]>} : tensor<2x12xf32>
    distributed.DistributedYield (%s : tensor<2x12xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 1, position = 0}}
  %y = distributed.CastLocalToGlobal %b axes (%held : !axis.factor_group<2>, %local12 : !axis.factor_group<12>) : tensor<1x1xf32> -> tensor<2x12xf32>
}

// -----

// One run in 4 chunks over neighbours cut differently: a kernel holding the local 8 as one digit, then a kernel and an all-gather holding it as 2·2·2. They chunk the tile between them alike, so no join or split sits between them.
// CHECK-LABEL: module @mismatched_cuts_one_run
// FUSE-LABEL: module @mismatched_cuts_one_run
// CHECK-NOT: stablehlo.concatenate
// CHECK-COUNT-4: distributed.Collective %{{.*}} : tensor<1x2xf32> on {{.*}} to tensor<2x2xf32>
// CHECK: stablehlo.concatenate {{.*}} -> tensor<2x8xf32>
module @mismatched_cuts_one_run {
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
  %fa = axis.factor %l8 : !distributed.device_local_axis<8><2, 4>
  %fb = axis.factor %l8 : !distributed.device_local_axis<8><2, 2>
  %fc = axis.factor %l8 : !distributed.device_local_axis<8><2, 1>
  %sa = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>)
  %sb = axis.product (%fb : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 2>)
  %sc = axis.product (%fc : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 1>)
  %cut8 = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>, %fb : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 2>, %fc : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 1>)
  %lg = distributed.DeviceLocalAxis 2 : <2>
  %fg = axis.factor %lg : !distributed.device_local_axis<2><2, 1>
  %gathered = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%fp : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fa : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>, %fb : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 2>, %fc : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 1>)
  %mesh_out = axis.product (%fg : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %fa : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 4>, %fb : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 2>, %fc : !axis.axis_factor<!distributed.device_local_axis<8>, 2, 1>)
  %map = axis.map %mesh_in to %mesh_out : [!axis.factor_group<16>] [!axis.factor_group<16>]
  %g = stablehlo.constant dense<1.0> : tensor<2x8xf32>
  %x = distributed.CastGlobalToLocal %g axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<2x8xf32> -> tensor<1x1xf32>
  %a = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.add %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}}
  %b = distributed.DistributedKernel (%a : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %sa : !axis.factor_group<2>, %sb : !axis.factor_group<2>, %sc : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<2x8xf32>):
    %s = stablehlo.multiply %arg, %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>} : tensor<2x8xf32>
    distributed.DistributedYield (%s : tensor<2x8xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 1}}
  %h_e = distributed.Collective %b : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 2}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %cut8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// A gather reducing over its held rows, chunked along a device-local digit of
// its edges: each copy runs the gather's base case on its half of the edges,
// with the rows' owner mask, and the halves are joined.
// CHECK-LABEL: module @gather_held_rows_chunked_edges
// CHECK: stablehlo.slice %{{.*}} [0:4, 0:1]
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.compare EQ
// CHECK: "stablehlo.gather"({{.*}}) {{.*}} : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
// CHECK: stablehlo.select
// CHECK: stablehlo.slice %{{.*}} [4:8, 0:1]
// CHECK: distributed.DistributedKernel
// CHECK: stablehlo.compare EQ
// CHECK: "stablehlo.gather"({{.*}}) {{.*}} : (tensor<4x4xf32>, tensor<4x1xi32>) -> tensor<4x4xf32>
// CHECK: stablehlo.select
// CHECK: stablehlo.concatenate {{.*}} -> tensor<8x4xf32>
module @gather_held_rows_chunked_edges {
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
  %r = distributed.DistributedKernel (%table : tensor<4x4xf32>, %ids : tensor<4x1xi32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8x4xf32>, %arg1: tensor<8x1xi32>):
    %g = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 4>}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>, <dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], []] : unreduced_axes = []>]>} : (tensor<8x4xf32>, tensor<8x1xi32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%g : tensor<8x4xf32>)
  } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
  %y = distributed.CastLocalToGlobal %r axes (%local : !axis.factor_group<2>, %none : !axis.factor_group<1>) : tensor<4x4xf32> -> tensor<8x4xf32>
}

// -----

// @edge_collective on a mesh that declares axis_collectives_in_flight, which
// the chunk mesh extends to its chunk axis.
// CHECK-LABEL: module @edge_collective_in_flight_mesh
// CHECK-COUNT-2: distributed.Collective %{{.*}} : tensor<1x4xf32> on {{.*}} to tensor<2x4xf32>
module @edge_collective_in_flight_mesh {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_collectives_in_flight = [1]}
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
  %h_e = distributed.Collective %x : tensor<1x1xf32> on %mesh_in : <16> to tensor<1x1xf32> on %mesh_out : <16> reduces () maps %map : !axis.map
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}
