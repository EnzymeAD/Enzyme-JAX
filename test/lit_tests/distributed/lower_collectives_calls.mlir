// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives=one-call=false %s | FileCheck %s --check-prefix=PER-STEP

// distributed-lower-collectives emits one StableHLO collective per call of a
// planned chain (chainCalls, CollectiveCalls.h), over the product group of the
// call's atoms:
//   - a reduce window, a run of all-reduces and whole peels, is one all_reduce;
//   - a gather window, a run of all-gathers whose digits land as one block, is
//     one all_gather, members listed in the block's order;
//   - a scatter window, a run of reduce-scatters whose placed digits are one
//     block, is one reduce_scatter, members listed in the block's order;
//   - any other step keeps its own collective.
// With one-call=false every step is its own collective. The inputs are
// hand-written, so each RUN line atomizes them first. The planned chains are
// noted per case (distributed-print-collective-plan=chain=true).

// A sum over both axes of a 4x4 mesh, planned as an all-reduce per axis, is
// one all_reduce whose one group holds all 16 devices.
// CHECK-LABEL: module @reduce_two_axes {
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]> : tensor<1x16xi64>
// CHECK-NOT: stablehlo.all_reduce
// PER-STEP-LABEL: module @reduce_two_axes {
// PER-STEP: "stablehlo.all_reduce"
// PER-STEP-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// PER-STEP: "stablehlo.all_reduce"
// PER-STEP-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]>
module @reduce_two_axes {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rep4_0 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep4_1 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<16xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f9 = axis.factor %rep4_0 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f11 = axis.factor %rep4_1 : !distributed.replication_axis<4> <4, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<16>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<16>, !axis.factor_group<4>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<16xf32>
  %h = distributed.Collective %in : tensor<16xf32> on %mesh_in : !axis.factor_group<16> to tensor<16xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// The same sum where axis0 is fast: the chain peels axis0 around axis1's
// all-reduce (reduce-scatter axis0, all-reduce axis1, all-gather axis0). The
// whole peel is in the reduce window, so it is one all_reduce over all 16
// devices.
// CHECK-LABEL: module @reduce_peel_two_axes {
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]> : tensor<1x16xi64>
// CHECK-NOT: stablehlo.all_reduce
// CHECK-NOT: stablehlo.all_gather
// PER-STEP-LABEL: module @reduce_peel_two_axes {
// PER-STEP: "stablehlo.reduce_scatter"
// PER-STEP: "stablehlo.all_reduce"
// PER-STEP: "stablehlo.all_gather"
module @reduce_peel_two_axes {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [8.0e9, 1.0e8]}

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rep4_0 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep4_1 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<2048xf32> 0
  %to0 = axis.getaxis tensor<2048xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xf32>, 0> <2048, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<2048xf32>, 0>, 2048, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<2048xf32>, 0> <2048, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<2048xf32>, 0>, 2048, 1>)
  %f9 = axis.factor %rep4_0 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f11 = axis.factor %rep4_1 : !distributed.replication_axis<4> <4, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<2048xf32>
  %h = distributed.Collective %in : tensor<2048xf32> on %mesh_in : !axis.factor_group<16> to tensor<2048xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2048xf32>> -> tensor<2048xf32>
}

// -----

// Nested peels: the chain peels axis0, then axis1, around axis2's all-reduce,
// and closes them in reverse. Both peels are whole, so the five steps are one
// all_reduce over all 8 devices.
// CHECK-LABEL: module @reduce_nested_peels {
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>
// CHECK-NOT: stablehlo.all_reduce
// CHECK-NOT: stablehlo.all_gather
// PER-STEP-LABEL: module @reduce_nested_peels {
// PER-STEP: "stablehlo.reduce_scatter"
// PER-STEP: "stablehlo.reduce_scatter"
// PER-STEP: "stablehlo.all_reduce"
// PER-STEP: "stablehlo.all_gather"
// PER-STEP: "stablehlo.all_gather"
module @reduce_nested_peels {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0, 1.0, 0.1]}

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4096xi8> 0
  %to0 = axis.getaxis tensor<4096xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f4 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f7 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f8 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f10 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f11 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f12 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f10 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<4096xi8>, 0> <4096, 1>
  %f14 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 4096, 1>)
  %f15 = axis.factor %to0 : !axis.shape_axis<tensor<4096xi8>, 0> <4096, 1>
  %f16 = axis.product (%f15 : !axis.axis_factor<!axis.shape_axis<tensor<4096xi8>, 0>, 4096, 1>)
  %f17 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %f18 = axis.product (%f17 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f19 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f20 = axis.product (%f19 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f21 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %f22 = axis.product (%f21 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f23 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f24 = axis.product (%f23 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f25 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %f26 = axis.product (%f25 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f27 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f28 = axis.product (%f27 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %f14, %f18, %f22, %f26 to %f16, %f20, %f24, %f28 : [!axis.factor_group<4096>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<4096>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4096xi8>
  %h = distributed.Collective %in : tensor<4096xi8> on %f4 : !axis.factor_group<8> to tensor<4096xi8> on %f8 : !axis.factor_group<8> reduces (%f12 : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<i8>, %rhs_v: tensor<i8>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4096xi8>> -> tensor<4096xi8>
}

// -----

// A reduce window after a step of another kind: the chain reduce-scatters
// axis2's digit onto axis2, then all-reduces axis0 and axis1. The scatter
// stays, and the two all-reduces are one all_reduce over axis0 and axis1: two
// groups of 8, one holding devices 0 and 2 (the groups over axis0 and axis2
// put 0 with 1 instead).
// CHECK-LABEL: module @reduce_window_after_scatter {
// CHECK: %[[SCATTER:.+]] = "stablehlo.reduce_scatter"
// CHECK: "stablehlo.all_reduce"(%[[SCATTER]])
// CHECK-SAME: replica_groups = dense<{{.*\[([0-9]+, )*(0, ([0-9]+, )*2|2, ([0-9]+, )*0)[],].*}}> : tensor<2x8xi64>
// CHECK-NOT: stablehlo.all_reduce
// PER-STEP-LABEL: module @reduce_window_after_scatter {
module @reduce_window_after_scatter {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<2048xf32> 0
  %to0 = axis.getaxis tensor<1024xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xf32>, 0> <2048, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<2048xf32>, 0>, 2048, 1>)
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f13 = axis.factor %to0 : !axis.shape_axis<tensor<1024xf32>, 0> <1024, 1>
  %rhs0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f13 : !axis.axis_factor<!axis.shape_axis<tensor<1024xf32>, 0>, 1024, 1>)
  %f14 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f15 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f16 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs2 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<2048xf32>
  %h = distributed.Collective %in : tensor<2048xf32> on %mesh_in : !axis.factor_group<16> to tensor<1024xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<1024xf32>> -> tensor<1024xf32>
}

// -----

// A local slice onto an atom of an earlier reduce window, the second one in
// it: the chain all-reduces axis0 and axis1, gathers axis2's digit and slices
// it onto axis1. The window is one all_reduce over axis0 and axis1 (two groups
// of 4, one holding devices 0 and 6), and the slice still lowers, since every
// window step reaches the digit model.
// CHECK-LABEL: module @reduce_window_before_slice {
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{.*\[([0-9]+, )*(0, ([0-9]+, )*6|6, ([0-9]+, )*0)[],].*}}> : tensor<2x4xi64>
// CHECK-NOT: stablehlo.all_reduce
// CHECK: "stablehlo.all_gather"
// CHECK: stablehlo.dynamic_slice
// PER-STEP-LABEL: module @reduce_window_before_slice {
// PER-STEP-COUNT-2: "stablehlo.all_reduce"
// PER-STEP: "stablehlo.all_gather"
// PER-STEP: stablehlo.dynamic_slice
module @reduce_window_before_slice {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep_a = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep_c = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f9 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f11 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs1 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f13 = axis.factor %rep_a : !distributed.replication_axis<2> <2, 1>
  %lhs_a = axis.product (%f13 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f14 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %rhs_a = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f15 = axis.factor %rep_c : !distributed.replication_axis<2> <2, 1>
  %lhs_c = axis.product (%f15 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f16 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs_c = axis.product (%f16 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs_a, %lhs_c to %rhs0, %rhs1, %rhs_a, %rhs_c : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %mesh_in : !axis.factor_group<8> to tensor<8xf32> on %mesh_out : !axis.factor_group<8> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// Gathers on both axes of a 4x4 mesh into one dimension whose index holds
// axis1's digit above axis0's (the minor mesh axis as the major digit). The
// chain gathers axis0, then axis1, and the digits land as one block, so they
// are one all_gather that grows the dimension in place, its members listed
// with axis1's coordinate most significant, and no transpose follows.
// CHECK-LABEL: module @gather_two_axes_one_dimension {
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]]> : tensor<1x16xi64>
// CHECK-SAME: (tensor<1x4xf32>) -> tensor<16x4xf32>
// CHECK-NOT: stablehlo.all_gather
// CHECK-NOT: stablehlo.transpose
// PER-STEP-LABEL: module @gather_two_axes_one_dimension {
// PER-STEP-COUNT-2: "stablehlo.all_gather"
module @gather_two_axes_one_dimension {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rep4_0 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep4_1 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<4xf32> 0
  %to0 = axis.getaxis tensor<64xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f7 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<64xf32>, 0> <64, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<64xf32>, 0>, 64, 1>)
  %f9 = axis.factor %rep4_0 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f11 = axis.factor %rep4_1 : !distributed.replication_axis<4> <4, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<64>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<64>, !axis.factor_group<4>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<4xf32>
  %h = distributed.Collective %in : tensor<4xf32> on %mesh_in : !axis.factor_group<16> to tensor<64xf32> on %mesh_out : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xf32>> -> tensor<64xf32>
}

// -----

// A gather window inside an open peel: the chain peels axis0 (reduce-scatter
// of the tile to 1024), gathers axis1 and axis2, whose digits land as one
// block above the peeled tile, then closes the peel. The two gathers are one
// all_gather over axis1 and axis2 on the peel's sharded tile, and the peel's
// reduce_scatter and all_gather stay.
// CHECK-LABEL: module @gather_window_inside_peel {
// CHECK: %[[SCATTER:.+]] = "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK: }) {{.*}}: (tensor<4096xf32>) -> tensor<1024xf32>
// CHECK: %[[VIEW:.+]] = stablehlo.reshape %[[SCATTER]] : (tensor<1024xf32>) -> tensor<1x1024xf32>
// CHECK: "stablehlo.all_gather"(%[[VIEW]])
// CHECK-SAME: all_gather_dim = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]>
// CHECK-SAME: (tensor<1x1024xf32>) -> tensor<4x1024xf32>
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK-NOT: stablehlo.all_gather
// PER-STEP-LABEL: module @gather_window_inside_peel {
// PER-STEP: "stablehlo.reduce_scatter"
// PER-STEP-COUNT-3: "stablehlo.all_gather"
module @gather_window_inside_peel {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0e9, 1.0e8, 1.0e8]}
  func.func @main() {
    return
  }
  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep0 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4096xf32> 0
  %to0 = axis.getaxis tensor<16384xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<4096xf32>, 0> <4096, 1>
  %lhs0 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f10 : !axis.axis_factor<!axis.shape_axis<tensor<4096xf32>, 0>, 4096, 1>)
  %f11 = axis.factor %to0 : !axis.shape_axis<tensor<16384xf32>, 0> <16384, 1>
  %rhs0 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<16384xf32>, 0>, 16384, 1>)
  %f12 = axis.factor %rep0 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f14 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f15 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs2 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f16 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs3 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<16384>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16384>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<4096xf32>
  %h = distributed.Collective %in : tensor<4096xf32> on %mesh_in : !axis.factor_group<16> to tensor<16384xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %r = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16384xf32>> -> tensor<16384xf32>
}

// -----

// Gathers on both axes into two dimensions: the digits land with a tile digit
// between them, so they are no block and stay two all_gathers, each growing
// its own dimension, with no transpose.
// CHECK-LABEL: module @gather_two_dimensions {
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 0
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: all_gather_dim = 2
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]>
// CHECK-NOT: stablehlo.transpose
module @gather_two_dimensions {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rep4_0 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep4_1 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<4x4xf32> 0
  %ti1 = axis.getaxis tensor<4x4xf32> 1
  %to0 = axis.getaxis tensor<16x16xf32> 0
  %to1 = axis.getaxis tensor<16x16xf32> 1
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %ti0 : !axis.shape_axis<tensor<4x4xf32>, 0> <4, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 0>, 4, 1>)
  %f7 = axis.factor %to0 : !axis.shape_axis<tensor<16x16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 0>, 16, 1>)
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f9 = axis.factor %ti1 : !axis.shape_axis<tensor<4x4xf32>, 1> <4, 1>
  %lhs1 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %f9 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 1>, 4, 1>)
  %f10 = axis.factor %to1 : !axis.shape_axis<tensor<16x16xf32>, 1> <16, 1>
  %rhs1 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 1>, 16, 1>)
  %f11 = axis.factor %rep4_0 : !distributed.replication_axis<4> <4, 1>
  %lhs2 = axis.product (%f11 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f13 = axis.factor %rep4_1 : !distributed.replication_axis<4> <4, 1>
  %lhs3 = axis.product (%f13 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f14 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs3 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<16>, !axis.factor_group<16>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<16>, !axis.factor_group<16>, !axis.factor_group<4>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<4x4xf32>
  %h = distributed.Collective %in : tensor<4x4xf32> on %mesh_in : !axis.factor_group<16> to tensor<16x16xf32> on %mesh_out : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16x16xf32>> -> tensor<16x16xf32>
}

// -----

// Reduce-scatters on both axes of a 4x4 mesh into one dimension whose index
// holds axis1's digit above axis0's. The chain scatters axis0, then axis1, and
// the digits they place are one block of the tile, so they are one
// reduce_scatter of that dimension, its members listed with axis1's
// coordinate most significant, and no transpose comes before it.
// CHECK-LABEL: module @scatter_two_axes_one_dimension {
// CHECK-NOT: stablehlo.transpose
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]]> : tensor<1x16xi64>
// CHECK-SAME: scatter_dimension = 0
// CHECK: }) {{.*}}: (tensor<16x4xf32>) -> tensor<1x4xf32>
// CHECK-NOT: stablehlo.reduce_scatter
// PER-STEP-LABEL: module @scatter_two_axes_one_dimension {
// PER-STEP-COUNT-2: "stablehlo.reduce_scatter"
module @scatter_two_axes_one_dimension {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<64xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<64xf32>, 0> <64, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<64xf32>, 0>, 64, 1>)
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f10 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs0 to %rhs0 : [!axis.factor_group<64>] [!axis.factor_group<64>]

  %in = tensor.empty() : tensor<64xf32>
  %h = distributed.Collective %in : tensor<64xf32> on %mesh_in : !axis.factor_group<16> to tensor<4xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
}

// -----

// Reduce-scatters on both axes into two dimensions: the digits they place
// have a tile digit between them, so they are no block and stay two
// reduce_scatters, with no transpose.
// CHECK-LABEL: module @scatter_two_dimensions {
// CHECK-NOT: stablehlo.transpose
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK-SAME: scatter_dimension = 0
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]>
// CHECK-SAME: scatter_dimension = 1
// CHECK-NOT: stablehlo.transpose
module @scatter_two_dimensions {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<16x16xf32> 0
  %ti1 = axis.getaxis tensor<16x16xf32> 1
  %to0 = axis.getaxis tensor<4x4xf32> 0
  %to1 = axis.getaxis tensor<4x4xf32> 1
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<16x16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 0>, 16, 1>)
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f9 = axis.factor %to0 : !axis.shape_axis<tensor<4x4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f9 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 0>, 4, 1>)
  %f10 = axis.factor %ti1 : !axis.shape_axis<tensor<16x16xf32>, 1> <16, 1>
  %lhs1 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 1>, 16, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f12 = axis.factor %to1 : !axis.shape_axis<tensor<4x4xf32>, 1> <4, 1>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %f12 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<16>, !axis.factor_group<16>] [!axis.factor_group<16>, !axis.factor_group<16>]

  %in = tensor.empty() : tensor<16x16xf32>
  %h = distributed.Collective %in : tensor<16x16xf32> on %mesh_in : !axis.factor_group<16> to tensor<4x4xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4x4xf32>> -> tensor<4x4xf32>
}

// -----

// A scatter window over two dimensions of the tile: axis0's digit is the
// minor digit of dimension 0 and axis1's the major digit of dimension 1, so
// the two are adjacent in the tile and one reduce_scatter of their merged
// dimension, with no transpose.
// CHECK-LABEL: module @scatter_across_dimensions {
// CHECK-NOT: stablehlo.transpose
// CHECK: stablehlo.reshape %{{.+}} : (tensor<16x16xf32>) -> tensor<4x16x4xf32>
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]]> : tensor<1x16xi64>
// CHECK-SAME: scatter_dimension = 1
// CHECK: }) {{.*}}: (tensor<4x16x4xf32>) -> tensor<4x1x4xf32>
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK-NOT: stablehlo.transpose
// PER-STEP-LABEL: module @scatter_across_dimensions {
// PER-STEP-COUNT-2: "stablehlo.reduce_scatter"
module @scatter_across_dimensions {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %ti0 = axis.getaxis tensor<16x16xf32> 0
  %to0 = axis.getaxis tensor<4x4xf32> 0
  %ti1 = axis.getaxis tensor<16x16xf32> 1
  %to1 = axis.getaxis tensor<4x4xf32> 1
  %f7 = axis.factor %ti0 : !axis.shape_axis<tensor<16x16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f7 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 0>, 16, 1>)
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<4x4xf32>, 0> <4, 1>
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 0>, 4, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %f10 = axis.factor %ti1 : !axis.shape_axis<tensor<16x16xf32>, 1> <16, 1>
  %lhs1 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<16x16xf32>, 1>, 16, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f12 = axis.factor %to1 : !axis.shape_axis<tensor<4x4xf32>, 1> <4, 1>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %f12 : !axis.axis_factor<!axis.shape_axis<tensor<4x4xf32>, 1>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<16>, !axis.factor_group<16>] [!axis.factor_group<16>, !axis.factor_group<16>]
  %in = tensor.empty() : tensor<16x16xf32>
  %h = distributed.Collective %in : tensor<16x16xf32> on %mesh_in : !axis.factor_group<16> to tensor<4x4xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4x4xf32>> -> tensor<4x4xf32>
  %final = stablehlo.negate %v : tensor<4x4xf32>
}

// -----

// The longest run of scatters whose digits are one block, though a shorter
// run is not one: on a 2x2x2 mesh the chain scatters axis0, axis2 and axis1,
// placing the digits at positions 0, 2 and 1 of the tile. The first two are
// no block, all three are, so they are one reduce_scatter over all eight
// devices with no transpose.
// CHECK-LABEL: module @scatter_window_longest_block {
// CHECK-NOT: stablehlo.transpose
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>
// CHECK-SAME: scatter_dimension = 0
// CHECK: }) {{.*}}: (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK-NOT: stablehlo.transpose
// PER-STEP-LABEL: module @scatter_window_longest_block {
// PER-STEP-COUNT-3: "stablehlo.reduce_scatter"
module @scatter_window_longest_block {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0e9, 1.0e8, 1.0e9]}

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %ti0 = axis.getaxis tensor<32xf32> 0
  %to0 = axis.getaxis tensor<4xf32> 0
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<32xf32>, 0> <32, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<32xf32>, 0>, 32, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f13 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f14 = axis.factor %to0 : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %rhs0 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f13 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f14 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs0 to %rhs0 : [!axis.factor_group<32>] [!axis.factor_group<32>]
  %in = tensor.empty() : tensor<32xf32>
  %h = distributed.Collective %in : tensor<32xf32> on %mesh_in : !axis.factor_group<8> to tensor<4xf32> on %mesh_out : !axis.factor_group<8> reduces (%red0 : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xf32>> -> tensor<4xf32>
  %final = stablehlo.negate %v : tensor<4xf32>
}

// -----

// A scatter window after steps that change the tile's digits: the chain
// slices axis2's first atom, scatters axis0, gathers axis1's first atom, then
// scatters axis1's second atom and axis2's second atom. The window's block is
// read from the digits as they stand after the gather, and the last two
// scatters are one reduce_scatter.
// CHECK-LABEL: module @scatter_window_after_local_change {
// CHECK: stablehlo.dynamic_slice
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 16], [1, 17], {{.*}}]> : tensor<16x2xi64>
// CHECK: "stablehlo.all_gather"
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 1, 5], [2, 6, 3, 7], {{.*}}]> : tensor<8x4xi64>
// CHECK-NOT: stablehlo.reduce_scatter
// PER-STEP-LABEL: module @scatter_window_after_local_change {
// PER-STEP-COUNT-3: "stablehlo.reduce_scatter"
module @scatter_window_after_local_change {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 16>, !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 16> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 16> <2, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<2, 16> <2, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %ti0 = axis.getaxis tensor<64xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %f10 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<64xf32>, 0> <64, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %f11 : !axis.axis_factor<!axis.shape_axis<tensor<64xf32>, 0>, 64, 1>)
  %f12 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %f13 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <4, 2>
  %f14 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <2, 1>
  %f15 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %f16 = axis.factor %p0 : !distributed.physical_comm_axis<2, 16> <2, 1>
  %f17 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %f13 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 4, 2>, %f14 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 2, 1>, %f15 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %f16 : !axis.axis_factor<!distributed.physical_comm_axis<2, 16>, 2, 1>, %f17 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f18 = axis.factor %p2 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lhs_r0 = axis.product (%f18 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %f19 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %rhs_r0 = axis.product (%f19 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f20 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs_r1 = axis.product (%f20 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f21 = axis.factor %p1 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rhs_r1 = axis.product (%f21 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %map = axis.map %lhs0, %lhs_r0, %lhs_r1 to %rhs0, %rhs_r0, %rhs_r1 : [!axis.factor_group<128>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<128>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<64xf32>
  %h = distributed.Collective %in : tensor<64xf32> on %mesh_in : !axis.factor_group<32> to tensor<8xf32> on %mesh_out : !axis.factor_group<32> reduces (%red0 : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
  %final = stablehlo.negate %v : tensor<8xf32>
}

// -----

// A single scatter over two atoms of one axis whose digits are adjacent but
// in the reverse of step order: its atoms are listed in the digits' order, so
// it needs no transpose, with or without one-call.
// CHECK-LABEL: module @single_scatter_block_order {
// CHECK-NOT: stablehlo.transpose
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2, 1, 3]]>
// CHECK-NOT: stablehlo.transpose
// PER-STEP-LABEL: module @single_scatter_block_order {
// PER-STEP-NOT: stablehlo.transpose
// PER-STEP: "stablehlo.reduce_scatter"
// PER-STEP-SAME: replica_groups = dense<{{\[}}[0, 2, 1, 3]]>
// PER-STEP-NOT: stablehlo.transpose
module @single_scatter_block_order {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %red0 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<2xf32> 0
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %f8 = axis.factor %to0 : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs0 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %f8 : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs0 to %rhs0 : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %mesh_in : !axis.factor_group<4> to tensor<2xf32> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2xf32>> -> tensor<2xf32>
  %final = stablehlo.negate %v : tensor<2xf32>
}

// -----

// A scatter window inside a peel: the chain peels axis0 around the
// reduce-scatters that place axis1's and axis2's digits. A peel around steps
// of another kind is not in a reduce window, so the peel keeps its
// reduce_scatter and all_gather, and the two inner scatters, which place
// adjacent digits, are one reduce_scatter over axis1 and axis2.
// CHECK-LABEL: module @peel_around_scatters {
// CHECK-NOT: stablehlo.all_reduce
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]>
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15]]>
// CHECK-NOT: stablehlo.all_reduce
// PER-STEP-LABEL: module @peel_around_scatters {
// PER-STEP-COUNT-3: "stablehlo.reduce_scatter"
// PER-STEP: "stablehlo.all_gather"
module @peel_around_scatters {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0e9, 1.0e8, 1.0e8]}

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<2048xi8> 0
  %to0 = axis.getaxis tensor<512xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xi8>, 0> <2048, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 2048, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f13 = axis.factor %to0 : !axis.shape_axis<tensor<512xi8>, 0> <512, 1>
  %rhs0 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f13 : !axis.axis_factor<!axis.shape_axis<tensor<512xi8>, 0>, 512, 1>)
  %f14 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f15 = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <4, 1>
  %rhs1 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 4, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<2048>, !axis.factor_group<4>] [!axis.factor_group<2048>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<2048xi8>
  %h = distributed.Collective %in : tensor<2048xi8> on %mesh_in : !axis.factor_group<16> to tensor<512xi8> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<i8>, %rhs_v: tensor<i8>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<512xi8>> -> tensor<512xi8>
}

// -----

// Nested peels around a step of another kind: the chain peels axis0, then
// axis1, around the reduce-scatter placing axis2's digit. The window at the
// first scatter must end before it opens a peel it cannot close, so neither
// peel is merged and all five steps keep their own collective.
// CHECK-LABEL: module @negative_nested_peels_around_scatter {
// CHECK-NOT: stablehlo.all_reduce
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 8, 16, 24], [1, 9, 17, 25], {{.*}}]> : tensor<8x4xi64>
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2, 4, 6], [1, 3, 5, 7], {{.*}}]> : tensor<8x4xi64>
// CHECK: "stablehlo.reduce_scatter"
// CHECK: "stablehlo.all_gather"
// CHECK: "stablehlo.all_gather"
// CHECK-NOT: stablehlo.all_reduce
module @negative_nested_peels_around_scatter {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 8>, !distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0e9, 2.0e9, 1.0e8]}

  func.func @main() {
    return
  }

  %p0, %p1, %p2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 8>, !distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %rep2 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<2048xf32> 0
  %to0 = axis.getaxis tensor<1024xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xf32>, 0> <2048, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<2048xf32>, 0>, 2048, 1>)
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f13 = axis.factor %to0 : !axis.shape_axis<tensor<1024xf32>, 0> <1024, 1>
  %rhs0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f13 : !axis.axis_factor<!axis.shape_axis<tensor<1024xf32>, 0>, 1024, 1>)
  %f14 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f15 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %rhs1 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>)
  %f16 = axis.factor %rep2 : !distributed.replication_axis<4> <4, 1>
  %lhs2 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f17 = axis.factor %p1 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %rhs2 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<2048xf32>
  %h = distributed.Collective %in : tensor<2048xf32> on %mesh_in : !axis.factor_group<32> to tensor<1024xf32> on %mesh_out : !axis.factor_group<32> reduces (%red0 : !axis.factor_group<32>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<1024xf32>> -> tensor<1024xf32>
}

// -----

// An all-reduce followed by the gather closing a peel opened before it: the
// chain peels axis0 around the reduce-scatters of axis1 and axis2 and the
// all-reduce of axis3. The reduce window at the all-reduce must not take the
// gather, so axis3's all_reduce stays alone and the peel keeps its scatter and
// gather, while the two inner scatters are one scatter window over axis1 and
// axis2.
// CHECK-LABEL: module @peel_around_scatters_and_reduce {
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: tensor<8x4xi64>
// CHECK: "stablehlo.reduce_scatter"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2, 4, 6], [1, 3, 5, 7], {{.*}}]> : tensor<8x4xi64>
// CHECK-NOT: stablehlo.reduce_scatter
// CHECK: "stablehlo.all_reduce"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3], {{.*}}]> : tensor<16x2xi64>
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: tensor<8x4xi64>
module @peel_around_scatters_and_reduce {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 8>, !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [8.0e9, 1.0e8, 1.0e8, 1.0e8]}

  func.func @main() {
    return
  }

  %p0, %p1, %p2, %p3 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 8>, !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %rep4 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %ti0 = axis.getaxis tensor<2048xi8> 0
  %to0 = axis.getaxis tensor<512xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f3 = axis.factor %p2 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fp3_mesh_in = axis.factor %p3 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fp3_mesh_in : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f6 = axis.factor %p2 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fp3_mesh_out = axis.factor %p3 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fp3_mesh_out : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %f8 = axis.factor %p1 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f9 = axis.factor %p2 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %fp3_red0 = axis.factor %p3 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>, %f8 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %fp3_red0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f10 = axis.factor %ti0 : !axis.shape_axis<tensor<2048xi8>, 0> <2048, 1>
  %lhs0 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<2048xi8>, 0>, 2048, 1>)
  %f11 = axis.factor %p1 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f12 = axis.factor %p2 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f13 = axis.factor %to0 : !axis.shape_axis<tensor<512xi8>, 0> <512, 1>
  %rhs0 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f13 : !axis.axis_factor<!axis.shape_axis<tensor<512xi8>, 0>, 512, 1>)
  %f14 = axis.factor %rep4 : !distributed.replication_axis<4> <4, 1>
  %lhs1 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f15 = axis.factor %p0 : !distributed.physical_comm_axis<4, 8> <4, 1>
  %rhs1 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<4, 8>, 4, 1>)
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f16 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p3 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs2 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2048>, !axis.factor_group<4>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<2048xi8>
  %h = distributed.Collective %in : tensor<2048xi8> on %mesh_in : !axis.factor_group<32> to tensor<512xi8> on %mesh_out : !axis.factor_group<32> reduces (%red0 : !axis.factor_group<32>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<i8>, %rhs_v: tensor<i8>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<512xi8>> -> tensor<512xi8>
}

// -----

// A gather that completes a piece relabel is not merged with the gather
// before it: the piece (P3, P2) -> (P2, P3) of two mesh digits is gathered by
// axis0, then axis1, whose gather completes the relabel, so both keep their
// all_gather, the second followed by the relabel's reshape.
// CHECK-LABEL: module @negative_gather_across_relabel {
// CHECK: "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 2, 4], [1, 3, 5]]>
// CHECK: %[[GATHER:.+]] = "stablehlo.all_gather"
// CHECK-SAME: replica_groups = dense<{{\[}}[0, 1], [2, 3], [4, 5]]>
// CHECK-NEXT: stablehlo.reshape %[[GATHER]] : (tensor<2x3x2xf32>) -> tensor<2x2x3xf32>
module @negative_gather_across_relabel {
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
