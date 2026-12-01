// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-collective-plan %s 2>&1 >/dev/null | FileCheck %s --check-prefix=RAW
// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan=chain=true %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CHAIN

// distributed-print-collective-plan reports a collective's normal form as a
// remark (remarks go to stderr, so the RUN lines discard stdout). Each mesh
// atom line reads `mesh<axis>.<atom>: extent E stride S in <role> out <role>
// => <primitive>`, where `in` is where the atom's input digit goes and `out`
// is where its output digit comes from; tile atoms list the atom they pair
// with; the payload is the per-device input tile in bytes. One module per
// role pair. Inputs are not written in atomic form; the first RUN line
// atomizes them first.

// Reduced -> replicate: the reduced atom's output is drawn from a replication, so each device ends with the full sum (all-reduce).
// CHECK: mesh0.0: extent 2 stride 1 in reduced out replicate => all-reduce
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: reduction: add
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in reduced out replicate => all-reduce
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: reduction: add
// RAW-NEXT: payload bytes: 16
module @all_reduce {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<4xf32> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Same as all_reduce but the reduction body is not a recognized associative op, so its kind is reported as unknown.
// CHECK: mesh0.0: extent 2 stride 1 in reduced out replicate => all-reduce
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: reduction: unknown
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in reduced out replicate => all-reduce
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: reduction: unknown
// RAW-NEXT: payload bytes: 16
module @all_reduce_unrecognized_body {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<4xf32> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.subtract %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Reduced -> tile: the reduced atom's output digit is a piece of the input tile dimension, so the sum is scattered (reduce-scatter). The in-tile pair 4 -> (mesh 2, out tile 2) atomizes into in0.0 -> mesh0.0 and in0.1 -> out0.0.
// CHECK: mesh0.0: extent 2 stride 1 in reduced out tile(in0.0) => reduce-scatter
// CHECK-NEXT: in0.0: extent 2 pairs mesh0.0
// CHECK-NEXT: in0.1: extent 2 pairs out0.0
// CHECK-NEXT: out0.0: extent 2 pairs in0.1
// CHECK-NEXT: reduction: max
// CHECK-NEXT: payload bytes: 16
// RAW: print-collective-plan: no plan (collective is not atomic)
module @reduce_scatter {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<2xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f6 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs0 to %rhs0 : [!axis.factor_group<4>] [!axis.factor_group<4>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<2xf32> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.maximum %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
}

// -----

// Reduced -> mesh: mesh1 is reduced and its output comes from mesh0, whose own input goes to mesh1 (mesh0 needs a permute, and mesh1 reduces then permutes).
// CHECK: mesh0.0: extent 2 stride 1 in mesh(mesh1.0) out replicate => permute
// CHECK-NEXT: mesh1.0: extent 2 stride 1 in reduced out mesh(mesh0.0) => reduce-then-permute
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: reduction: add
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in mesh(mesh1.0) out replicate => permute
// RAW-NEXT: mesh1.0: extent 2 stride 1 in reduced out mesh(mesh0.0) => reduce-then-permute
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: reduction: add
// RAW-NEXT: payload bytes: 16
module @reduce_then_permute {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f6 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f7 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs1 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<4> to tensor<4xf32> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Tile -> replicate: the mesh atom's input digit becomes part of the larger output tile, and every device holds the result (all-gather).
// CHECK: mesh0.0: extent 2 stride 1 in tile(out0.0) out replicate => all-gather
// CHECK-NEXT: in0.0: extent 2 pairs out0.1
// CHECK-NEXT: out0.0: extent 2 pairs mesh0.0
// CHECK-NEXT: out0.1: extent 2 pairs in0.0
// CHECK-NEXT: payload bytes: 8
// RAW: print-collective-plan: no plan (collective is not atomic)
module @all_gather {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f4 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : !axis.factor_group<2> to tensor<4xf32> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Tile -> tile: the mesh atom moves from input dim 1 to output dim 0's split (all-to-all).
// CHECK: mesh0.0: extent 2 stride 1 in tile(out1.0) out tile(in0.0) => tile-to-tile
// CHECK-NEXT: in0.0: extent 2 pairs mesh0.0
// CHECK-NEXT: in0.1: extent 2 pairs out0.0
// CHECK-NEXT: out0.0: extent 2 pairs in0.1
// CHECK-NEXT: out1.0: extent 2 pairs mesh0.0
// CHECK-NEXT: payload bytes: 16
// RAW: print-collective-plan: no plan (collective is not atomic)
module @tile_to_tile {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4x1xf32> 0
  %ti1 = axis.getaxis tensor<4x1xf32> 1
  %to0 = axis.getaxis tensor<2x2xf32> 0
  %to1 = axis.getaxis tensor<2x2xf32> 1
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<4x1xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<4x1xf32>, 0>, 4, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<2x2xf32>, 0> <2, 1>
  %rhs0 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f5 : !axis.axis_factor<!axis.shape_axis<tensor<2x2xf32>, 0>, 2, 1>)
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %to1 : !axis.shape_axis<tensor<2x2xf32>, 1> <2, 1>
  %rhs1 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<2x2xf32>, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4x1xf32>
  %h = distributed.Collective %in : tensor<4x1xf32> on %mesh_in : !axis.factor_group<2> to tensor<2x2xf32> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2x2xf32>> -> tensor<2x2xf32>
}

// -----

// Replicate -> tile: the input is replicated and each device keeps its own slice of the output tile (free).
// CHECK: mesh0.0: extent 2 stride 1 in replicate out tile(in0.0) => local-slice
// CHECK-NEXT: in0.0: extent 2 pairs mesh0.0
// CHECK-NEXT: in0.1: extent 2 pairs out0.0
// CHECK-NEXT: out0.0: extent 2 pairs in0.1
// CHECK-NEXT: payload bytes: 16
// RAW: print-collective-plan: no plan (collective is not atomic)
module @local_slice {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<2xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %rhs0 = axis.product (%f4 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs1 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f7 = axis.factor %to0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f7 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<2>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<2xf32> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
}

// -----

// Replicate -> replicate: replicated in, replicated out; no communication.
// CHECK: mesh0.0: extent 2 stride 1 in replicate out replicate => no-op
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in replicate out replicate => no-op
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: payload bytes: 16
module @replicate_to_replicate {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f4 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs1 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %rhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f7 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f7 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs2 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<4xf32> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Mesh -> same mesh atom: each device keeps its own digit; no communication.
// CHECK: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => no-op
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: payload bytes: 16
module @identity {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f4 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs1 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<2> to tensor<4xf32> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Mesh -> mesh: the two mesh atoms swap digits (collective permute).
// CHECK: mesh0.0: extent 2 stride 1 in mesh(mesh1.0) out mesh(mesh1.0) => permute
// CHECK-NEXT: mesh1.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => permute
// CHECK-NEXT: in0.0: extent 4 pairs out0.0
// CHECK-NEXT: out0.0: extent 4 pairs in0.0
// CHECK-NEXT: payload bytes: 16
// RAW: mesh0.0: extent 2 stride 1 in mesh(mesh1.0) out mesh(mesh1.0) => permute
// RAW-NEXT: mesh1.0: extent 2 stride 1 in mesh(mesh0.0) out mesh(mesh0.0) => permute
// RAW-NEXT: in0.0: extent 4 pairs out0.0
// RAW-NEXT: out0.0: extent 4 pairs in0.0
// RAW-NEXT: payload bytes: 16
module @permute {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %lhs1 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs1 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs2 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs2 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<4> to tensor<4xf32> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// A coprime swap (P2, in0:3) -> (out0:3, P2) is one indivisible piece: the normal form lists it, and the decomposer gathers the mesh digit (priced as a gather: the payload doubles), relabels the piece once both of its input digits are local, and slices the mesh digit back.
// CHECK: mesh0.0: extent 2 stride 1 in piece(0)[0] out piece(0)[1] => piece
// CHECK-NEXT: in0.0: extent 3 in piece 0 at 1
// CHECK-NEXT: out0.0: extent 3 in piece 0 at 0
// CHECK-NEXT: piece0: extent 6 lhs mesh0.0, in0.0 rhs out0.0, mesh0.0
// RAW: mesh0.0: extent 2 stride 1 in piece(0)[0] out piece(0)[1] => piece
// RAW: piece0: extent 6 lhs mesh0.0, in0.0 rhs out0.0, mesh0.0
// CHAIN: piece0: extent 6 lhs mesh0.0, in0.0 rhs out0.0, mesh0.0
// CHAIN: chain: 2 steps
// CHAIN-NEXT: step 0: all-gather
// CHAIN-NEXT: atoms: axis0.0(x2)
// CHAIN-NEXT: payload: 12 -> 24
// CHAIN: relabel piece0 from dims 0, 1
// CHAIN-NEXT: step 1: local-slice
// CHAIN-NEXT: atoms: axis0.0(x2)
// CHAIN-NEXT: payload: 24 -> 12
// CHAIN: semantics: verified
module @indivisible_piece {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %p2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in0 = axis.getaxis tensor<3xf32> 0
  %in0_3 = axis.factor %in0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %lhs = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>)
  %out0 = axis.getaxis tensor<3xf32> 0
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %rhs = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>, %p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]
  %local = tensor.empty() : tensor<3xf32>
  %h = distributed.Collective %local : tensor<3xf32> on %mesh : !axis.factor_group<2> to tensor<3xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xf32>> -> tensor<3xf32>
}

// -----

// A mesh digit of 4 between local digits of 3 forms two indivisible pieces of
// extent 12 (4*3 against 3*2*2), each followed by a shared minor 12.
// - The in and out roles of the mesh digit name different pieces.
// - The tile-to-tile atom keeps its own unit.
// - Each piece's input mesh digit is gathered next to the piece's local digit
//   (mesh0.1 before in0.0, mesh0.2 between in1.1 and in1.2), which relabels
//   the piece; each output mesh digit's slice waits for that gather.
// - With grouped steps (the default) all three mesh digits, the tile-to-tile
//   one included, are one all-gather over the axis followed by three slices
//   (15221 against 22110 for an all-to-all, two gathers and two slices).
// CHECK: mesh0.0: extent 2 stride 8 in tile(out0.0) out tile(in1.0) => tile-to-tile
// CHECK-NEXT: mesh0.1: extent 4 stride 2 in piece(0)[0] out piece(1)[0] => piece
// CHECK-NEXT: mesh0.2: extent 2 stride 1 in piece(1)[1] out piece(0)[1] => piece
// CHECK: piece0: extent 12 lhs mesh0.1, in0.0 rhs out0.1, mesh0.2, out0.2
// CHECK-NEXT: piece1: extent 12 lhs in1.1, mesh0.2, in1.2 rhs mesh0.1, out1.0
// CHAIN: piece1: extent 12 lhs in1.1, mesh0.2, in1.2 rhs mesh0.1, out1.0
// CHAIN: chain: 4 steps
// CHAIN-NEXT: step 0: all-gather
// CHAIN-NEXT: atoms: axis0.0(x2) axis0.1(x4) axis0.2(x2)
// CHAIN: relabel piece0 from dims 1, 2
// CHAIN-NEXT: relabel piece1 from dims 6, 7, 8
// CHAIN-NEXT: step 1: local-slice
// CHAIN-NEXT: atoms: axis0.0(x2)
// CHAIN: step 2: local-slice
// CHAIN-NEXT: atoms: axis0.1(x4)
// CHAIN: step 3: local-slice
// CHAIN-NEXT: atoms: axis0.2(x2)
// CHAIN: semantics: verified
module @piece_mesh_digit_between_local_digits {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<16, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<16, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<16, 1> <2, 8>
  %b = axis.factor %p : !distributed.physical_comm_axis<16, 1> <4, 2>
  %c = axis.factor %p : !distributed.physical_comm_axis<16, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>, %b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>)

  %in0 = axis.getaxis tensor<36x144xf32> 0
  %in1 = axis.getaxis tensor<36x144xf32> 1
  %in0_36 = axis.factor %in0 : !axis.shape_axis<tensor<36x144xf32>, 0> <36, 1>
  %in1_2 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <2, 72>
  %in1_3 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <3, 24>
  %in1_24 = axis.factor %in1 : !axis.shape_axis<tensor<36x144xf32>, 1> <24, 1>

  %out0 = axis.getaxis tensor<144x36xf32> 0
  %out1 = axis.getaxis tensor<144x36xf32> 1
  %out0_2 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <2, 72>
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <3, 24>
  %out0_24 = axis.factor %out0 : !axis.shape_axis<tensor<144x36xf32>, 0> <24, 1>
  %out1_36 = axis.factor %out1 : !axis.shape_axis<tensor<144x36xf32>, 1> <36, 1>

  %lhs0 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>)
  %rhs0 = axis.product (%out0_2 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 2, 72>)
  %lhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %in0_36 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 0>, 36, 1>)
  %rhs1 = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 3, 24>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>, %out0_24 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 0>, 24, 1>)
  %lhs2 = axis.product (%in1_2 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 2, 72>)
  %rhs2 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 8>)
  %lhs3 = axis.product (%in1_3 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 3, 24>, %c : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 2, 1>, %in1_24 : !axis.axis_factor<!axis.shape_axis<tensor<36x144xf32>, 1>, 24, 1>)
  %rhs3 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 4, 2>, %out1_36 : !axis.axis_factor<!axis.shape_axis<tensor<144x36xf32>, 1>, 36, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<2>, !axis.factor_group<144>, !axis.factor_group<2>, !axis.factor_group<144>] [!axis.factor_group<2>, !axis.factor_group<144>, !axis.factor_group<2>, !axis.factor_group<144>]

  %local = tensor.empty() : tensor<36x144xf32>
  %h = distributed.Collective %local : tensor<36x144xf32> on %mesh : !axis.factor_group<16> to tensor<144x36xf32> on %mesh : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<144x36xf32>> -> tensor<144x36xf32>
}

// -----

// Two coprime mesh digits, (a=3, b=2) -> (b, a), form one mesh-only piece, which the printer marks. It is gathered and sliced like any piece: both digits are gathered (the first minor-most, the second next to it), relabeled, and sliced back.
// CHECK: piece0: extent 6 lhs mesh0.0, mesh1.0 rhs mesh1.0, mesh0.0 (mesh only)
// CHAIN: piece0: extent 6 lhs mesh0.0, mesh1.0 rhs mesh1.0, mesh0.0 (mesh only)
// CHAIN: chain: 4 steps
// CHAIN-NEXT: step 0: all-gather
// CHAIN-NEXT: atoms: axis0.0(x3)
// CHAIN: step 1: all-gather
// CHAIN-NEXT: atoms: axis1.0(x2)
// CHAIN: relabel piece0 from dims 1, 2
// CHAIN-NEXT: step 2: local-slice
// CHAIN-NEXT: atoms: axis0.0(x3)
// CHAIN: step 3: local-slice
// CHAIN-NEXT: atoms: axis1.0(x2)
// CHAIN: semantics: verified
module @mesh_only_piece {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %ax:2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>
  %a = axis.factor %ax#0 : !distributed.physical_comm_axis<3, 2> <3, 1>
  %b = axis.factor %ax#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in0 = axis.getaxis tensor<2xf32> 0
  %in0_2 = axis.factor %in0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_2 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %out0 = axis.getaxis tensor<2xf32> 0
  %out0_2 = axis.factor %out0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %a : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>, %out0_2 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<12>] [!axis.factor_group<12>]
  %local = tensor.empty() : tensor<2xf32>
  %h = distributed.Collective %local : tensor<2xf32> on %mesh : !axis.factor_group<6> to tensor<2xf32> on %mesh : !axis.factor_group<6> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
}

// -----

// A piece that holds a replicate atom, (P2, R3) -> (out0:3, R2), has no normal form and is reported with a reason.
// CHECK: print-collective-plan: no plan (an indivisible piece holds a replicate atom)
// RAW: print-collective-plan: no plan (an indivisible piece holds a replicate atom)
module @piece_with_replicate_atom {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %rep3 = distributed.ReplicationAxis 3 : !distributed.replication_axis<3>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep2b = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %p2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %p2b = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %r3 = axis.factor %rep3 : !distributed.replication_axis<3> <3, 1>
  %lhs0 = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %r3 : !axis.axis_factor<!distributed.replication_axis<3>, 3, 1>)
  %out0 = axis.getaxis tensor<3xf32> 0
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %r2 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %rhs0 = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>, %r2 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r2b = axis.factor %rep2b : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%r2b : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs1 = axis.product (%p2b : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<6>, !axis.factor_group<2>] [!axis.factor_group<6>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<f32>
  %h = distributed.Collective %local : tensor<f32> on %mesh : !axis.factor_group<2> to tensor<3xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xf32>> -> tensor<3xf32>
}
