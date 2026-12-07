// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering --distributed-fuse-collectives %s | FileCheck %s --check-prefix=FUSE

// A chunked collective's copies are chained: copy j + 1 of a chain's head
// reads its chunk through an optimization_barrier with copy j of the chain's
// last collective, so a backend's combiner can't merge the copies back into
// one collective.

// An edge in 2 chunks: the second all-gather reads its chunk through one barrier with the first's result.
// CHECK-LABEL: module @edge_collective_two_chunks
// CHECK: distributed.Collective
// CHECK-NEXT: %[[FIRST:.*]] = distributed.Await
// CHECK: %[[CHAINED:.*]]:2 = stablehlo.optimization_barrier %[[FIRST]], %{{.*}}
// CHECK-NEXT: distributed.Collective %[[CHAINED]]#1
// CHECK-NOT: stablehlo.optimization_barrier
module @edge_collective_two_chunks {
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

// An edge in 4 chunks: each all-gather after the first is chained to the one before it.
// CHECK-LABEL: module @edge_collective_four_chunks
// CHECK-NOT: stablehlo.optimization_barrier
// CHECK: %[[A0:.*]] = distributed.Await
// CHECK: %[[B1:.*]]:2 = stablehlo.optimization_barrier %[[A0]], %{{.*}}
// CHECK-NEXT: distributed.Collective %[[B1]]#1
// CHECK-NEXT: %[[A1:.*]] = distributed.Await
// CHECK: %[[B2:.*]]:2 = stablehlo.optimization_barrier %[[A1]], %{{.*}}
// CHECK-NEXT: distributed.Collective %[[B2]]#1
// CHECK-NEXT: %[[A2:.*]] = distributed.Await
// CHECK: %[[B3:.*]]:2 = stablehlo.optimization_barrier %[[A2]], %{{.*}}
// CHECK-NEXT: distributed.Collective %[[B3]]#1
// CHECK-NOT: stablehlo.optimization_barrier
module @edge_collective_four_chunks {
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
  %e = distributed.Await %h_e {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 4>, stage = 0, position = 0}} : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %r = distributed.CastLocalToGlobal %e axes (%gathered : !axis.factor_group<2>, %local8 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<2x8xf32>
}

// -----

// Two chained edges in 2 chunks: the head's second copy is chained to the
// second edge's first copy, and the second edge reads the head's copies
// directly, so distributed-fuse-collectives still fuses each chunk's pair.
// CHECK-LABEL: module @chained_edges_two_chunks
// CHECK: distributed.Collective
// CHECK-NEXT: %[[HEAD0:.*]] = distributed.Await
// CHECK: distributed.Collective %[[HEAD0]]
// CHECK-NEXT: %[[TAIL0:.*]] = distributed.Await
// CHECK: %[[CHAINED:.*]]:2 = stablehlo.optimization_barrier %[[TAIL0]], %{{.*}}
// CHECK-NEXT: distributed.Collective %[[CHAINED]]#1
// CHECK-NEXT: %[[HEAD1:.*]] = distributed.Await
// CHECK-NEXT: distributed.Collective %[[HEAD1]]
// CHECK-NOT: stablehlo.optimization_barrier
// FUSE-LABEL: module @chained_edges_two_chunks
// FUSE: %[[FUSED0:.*]] = distributed.Await
// FUSE: stablehlo.optimization_barrier %[[FUSED0]], %{{.*}}
// FUSE-COUNT-1: distributed.Collective
// FUSE-NOT: distributed.Collective
module @chained_edges_two_chunks {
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

// A run of a kernel alone, with no collective item, has no barrier.
// CHECK-LABEL: module @negative_kernel_only
// CHECK-NOT: stablehlo.optimization_barrier
module @negative_kernel_only {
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
