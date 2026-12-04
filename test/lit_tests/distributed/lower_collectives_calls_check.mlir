// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-lower-collectives=check-calls=true %s -o /dev/null 2>&1 | FileCheck %s

// With check-calls, distributed-lower-collectives decodes each merged call's
// op as the exported-program scorer does and remarks the steps the search
// priced for the call's window beside the decoded op's kind, its group's
// digits and the steps the decoder plans for it, both step lists with atoms
// read as device digits. A call that is one step gets no remark. The remarks
// come in the order of the cases.

// A reduce window, a peel of axis0 around axis1's all-reduce, decodes to the
// same peel.
// CHECK: remark: check-calls: priced {{\[}}[[STEPS:reduce-scatter atoms .*all-reduce atoms .*all-gather atoms .*]]] decoded all_reduce over (0, 1, 4) (1, 1, 4) {{\[}}[[STEPS]]]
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

// A gather window, its members listed minor axis first, decodes to the same
// gathers.
// CHECK: remark: check-calls: priced {{\[}}[[STEPS:all-gather atoms .*all-gather atoms .*]]] decoded all_gather over (0, 1, 4) (1, 1, 4) {{\[}}[[STEPS]]]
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

// A scatter window, its members listed minor axis first, decodes to the same
// reduce-scatters.
// CHECK: remark: check-calls: priced {{\[}}[[STEPS:reduce-scatter atoms .*reduce-scatter atoms .*]]] decoded reduce_scatter over (0, 1, 4) (1, 1, 4) {{\[}}[[STEPS]]]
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

// Gathers into two dimensions are two calls of one step each, with no remark.
// CHECK-NOT: remark: check-calls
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

// A sum over axis1 alone is one all-reduce step, with no remark.
// CHECK-NOT: remark: check-calls
module @single_all_reduce {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<16xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %f7 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f8 = axis.factor %ti0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f9 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f10 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 4>)
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f12 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %rhs2 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 1>)
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f14 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f15 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs3 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %fk1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %lhsk = axis.product (%fk1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>)
  %fk2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %rhsk = axis.product (%fk2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>)
  %fa = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %lhsa = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>)
  %fb = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %rhsa = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>)
  %map = axis.map %lhs0, %lhs3, %lhsa to %rhs0, %rhs3, %rhsa : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<8>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<8>]

  %in = tensor.empty() : tensor<16xf32>
  %h = distributed.Collective %in : tensor<16xf32> on %mesh_in : !axis.factor_group<16> to tensor<16xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// A reduce window over the digits of stride 4 and 1 of axis0 and over axis1,
// whose group holds two digits of axis0 that don't touch, decodes to the same
// all-reduces.
// CHECK: remark: check-calls: priced {{\[}}[[STEPS:.*all-reduce atoms \(0, 4, 2\) \(0, 1, 2\) .*]]] decoded all_reduce over (0, 4, 2) (0, 1, 2) (1, 1, 2) {{\[}}[[STEPS]]]
module @reduce_split_axis {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<16xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %f7 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 4>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 1>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f8 = axis.factor %ti0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f9 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f10 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 4>)
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f12 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %rhs2 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 1>)
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f14 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f15 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs3 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %fk1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %lhsk = axis.product (%fk1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>)
  %fk2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %rhsk = axis.product (%fk2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhsk to %rhs0, %rhs1, %rhs2, %rhs3, %rhsk : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<16xf32>
  %h = distributed.Collective %in : tensor<16xf32> on %mesh_in : !axis.factor_group<16> to tensor<16xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}

// -----

// A reduce window over the touching digits of stride 4 and 2 of axis0 and
// over axis1: the priced step's two atoms read as the one digit the decoder
// reads, and the decoded steps are the priced ones in either order, as their
// order is a tie.
// CHECK: remark: check-calls: priced {{\[}}[[S1:[^;]*]]; [[S2:[^;]*]]; ] decoded all_reduce over (0, 2, 4) (1, 1, 2) {{\[}}
// CHECK-DAG: [[S1]];
// CHECK-DAG: [[S2]];
module @reduce_touching_digits {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<16xf32> 0
  %to0 = axis.getaxis tensor<16xf32> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <8, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 8, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %f7 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 4>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>, %f7 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f8 = axis.factor %ti0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %lhs0 = axis.product (%f8 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %f9 = axis.factor %to0 : !axis.shape_axis<tensor<16xf32>, 0> <16, 1>
  %rhs0 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<16xf32>, 0>, 16, 1>)
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f10 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs1 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 4>
  %rhs1 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 4>)
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f12 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%f12 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 2>
  %rhs2 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 2>)
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f14 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f14 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f15 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs3 = axis.product (%f15 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %fk1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %lhsk = axis.product (%fk1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 1>)
  %fk2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 2> <2, 1>
  %rhsk = axis.product (%fk2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 2>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhsk to %rhs0, %rhs1, %rhs2, %rhs3, %rhsk : [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<16xf32>
  %h = distributed.Collective %in : tensor<16xf32> on %mesh_in : !axis.factor_group<16> to tensor<16xf32> on %mesh_out : !axis.factor_group<16> reduces (%red0 : !axis.factor_group<8>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<f32>, %rhs_v: tensor<f32>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<f32>
    stablehlo.return %r : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xf32>> -> tensor<16xf32>
}
