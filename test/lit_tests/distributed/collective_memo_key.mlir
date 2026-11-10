// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-atomize-collectives --distributed-check-collective-memo=report-all=true %s 2>&1 >/dev/null | sed -n 's/.*key=\(.*\) class=.*/\1/p' | sort | uniq | wc -l | FileCheck %s --check-prefix=DISTINCT
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-atomize-collectives --distributed-check-collective-memo=report-all=true %s 2>&1 >/dev/null | sed -n 's/.*key=\(.*\) class=.*/KEY \1/p' | FileCheck %s --check-prefix=SHARED

// The collective memo's key identifies a collective by its identity-free mask:
// digit roles and extents, pieces, reduction kind, element width and the
// payload's divisibility class. It is invariant under renumbering digits and
// relabelling tile atoms, and any other change to the mask gives another key.
// Local relabelings of tile atoms and the payload's size beyond its divisibility
// class do not reach the key.
//
// The twelve modules below have eleven distinct keys, so exactly one pair of
// them shares a key: @m0 and @m1, the first two modules.
// DISTINCT: 11
// SHARED: KEY [[KEY:b1 .*]]
// SHARED-NEXT: KEY [[KEY]]

// An all-gather digit and a tile-to-tile digit of extent 4.
module @m0 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [5.000000e+10, 5.000000e+10], axis_latencies = [1.000000e-06, 1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<16xi8> 0
  %to0 = axis.getaxis tensor<32xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<32xi8>, 0> <2, 16>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<32xi8>, 0>, 2, 16>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<32xi8>, 0> <4, 4>
  %lhs11 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs12 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<32xi8>, 0>, 4, 4>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<16xi8>, 0> <4, 4>
  %f14 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %lhs15 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 4, 4>)
  %rhs16 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f19 = axis.factor %ti0 : !axis.shape_axis<tensor<16xi8>, 0> <4, 1>
  %lhs17 = axis.product (%f19 : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 4, 1>)
  %f20 = axis.factor %to0 : !axis.shape_axis<tensor<32xi8>, 0> <4, 1>
  %rhs18 = axis.product (%f20 : !axis.axis_factor<!axis.shape_axis<tensor<32xi8>, 0>, 4, 1>)
  %rep23 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f24 = axis.factor %rep23 : !distributed.replication_axis<2> <2, 1>
  %lhs21 = axis.product (%f24 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f25 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %rhs22 = axis.product (%f25 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %map = axis.map %lhs7, %lhs11, %lhs15, %lhs17, %lhs21 to %rhs8, %rhs12, %rhs16, %rhs18, %rhs22 : [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<16xi8>
  %h = distributed.Collective %in : tensor<16xi8> on %mesh_in : !axis.factor_group<8> to tensor<32xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<32xi8>> -> tensor<32xi8>
}
// -----

// The same mask with its digits listed in the other order, the tile dimensions labelled differently and a larger payload: the same key.
module @m1 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10, 5.000000e+10], axis_latencies = [1.000000e-06, 1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<64xi8> 0
  %to0 = axis.getaxis tensor<128xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<128xi8>, 0> <2, 64>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<128xi8>, 0>, 2, 64>)
  %f9 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<128xi8>, 0> <4, 16>
  %lhs11 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>)
  %rhs12 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<128xi8>, 0>, 4, 16>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<64xi8>, 0> <4, 16>
  %f14 = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <4, 1>
  %lhs15 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 4, 16>)
  %rhs16 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 4, 1>)
  %f19 = axis.factor %ti0 : !axis.shape_axis<tensor<64xi8>, 0> <16, 1>
  %lhs17 = axis.product (%f19 : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 16, 1>)
  %f20 = axis.factor %to0 : !axis.shape_axis<tensor<128xi8>, 0> <16, 1>
  %rhs18 = axis.product (%f20 : !axis.axis_factor<!axis.shape_axis<tensor<128xi8>, 0>, 16, 1>)
  %rep23 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f24 = axis.factor %rep23 : !distributed.replication_axis<2> <2, 1>
  %lhs21 = axis.product (%f24 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f25 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs22 = axis.product (%f25 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs7, %lhs11, %lhs15, %lhs17, %lhs21 to %rhs8, %rhs12, %rhs16, %rhs18, %rhs22 : [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<16>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<16>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<64xi8>
  %h = distributed.Collective %in : tensor<64xi8> on %mesh_in : !axis.factor_group<8> to tensor<128xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<128xi8>> -> tensor<128xi8>
}
// -----

// The tile-to-tile digit has extent 2: a different key.
module @m2 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10, 5.000000e+10], axis_latencies = [1.000000e-06, 1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<8xi8> 0
  %to0 = axis.getaxis tensor<16xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<16xi8>, 0> <2, 8>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 2, 8>)
  %f9 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<16xi8>, 0> <2, 4>
  %lhs11 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rhs12 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 2, 4>)
  %f13 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <2, 4>
  %f14 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs15 = axis.product (%f13 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 2, 4>)
  %rhs16 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f19 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <4, 1>
  %lhs17 = axis.product (%f19 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 4, 1>)
  %f20 = axis.factor %to0 : !axis.shape_axis<tensor<16xi8>, 0> <4, 1>
  %rhs18 = axis.product (%f20 : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 4, 1>)
  %rep23 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f24 = axis.factor %rep23 : !distributed.replication_axis<2> <2, 1>
  %lhs21 = axis.product (%f24 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f25 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs22 = axis.product (%f25 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %map = axis.map %lhs7, %lhs11, %lhs15, %lhs17, %lhs21 to %rhs8, %rhs12, %rhs16, %rhs18, %rhs22 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xi8>
  %h = distributed.Collective %in : tensor<8xi8> on %mesh_in : !axis.factor_group<4> to tensor<16xi8> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16xi8>> -> tensor<16xi8>
}
// -----

// An all-reduce of extent 2 over a payload of 4 elements.
module @m3 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<4xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %lhs3 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs4 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %rep9 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f10 = axis.factor %rep9 : !distributed.replication_axis<2> <2, 1>
  %lhs7 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs8 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs3, %lhs7 to %rhs4, %rhs8 : [!axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<2>]
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = tensor.empty() : tensor<4xi8>
  %h = distributed.Collective %in : tensor<4xi8> on %mesh_in : !axis.factor_group<2> to tensor<4xi8> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// The reduced digit has extent 4: a different key.
module @m4 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<4xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %lhs3 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs4 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %rep9 = distributed.ReplicationAxis 4 : !distributed.replication_axis<4>
  %f10 = axis.factor %rep9 : !distributed.replication_axis<4> <4, 1>
  %lhs7 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<4>, 4, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %rhs8 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %map = axis.map %lhs3, %lhs7 to %rhs4, %rhs8 : [!axis.factor_group<4>, !axis.factor_group<4>] [!axis.factor_group<4>, !axis.factor_group<4>]
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %red0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %in = tensor.empty() : tensor<4xi8>
  %h = distributed.Collective %in : tensor<4xi8> on %mesh_in : !axis.factor_group<4> to tensor<4xi8> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// The payload has an odd element count, a different divisibility class: a different key.
module @m5 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<3xi8> 0
  %to0 = axis.getaxis tensor<3xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<3xi8>, 0> <3, 1>
  %lhs3 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 3, 1>)
  %f6 = axis.factor %to0 : !axis.shape_axis<tensor<3xi8>, 0> <3, 1>
  %rhs4 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 3, 1>)
  %rep9 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f10 = axis.factor %rep9 : !distributed.replication_axis<2> <2, 1>
  %lhs7 = axis.product (%f10 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %rhs8 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs3, %lhs7 to %rhs4, %rhs8 : [!axis.factor_group<3>, !axis.factor_group<2>] [!axis.factor_group<3>, !axis.factor_group<2>]
  %f12 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f12 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = tensor.empty() : tensor<3xi8>
  %h = distributed.Collective %in : tensor<3xi8> on %mesh_in : !axis.factor_group<2> to tensor<3xi8> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xi8>> -> tensor<3xi8>
}
// -----

// A reduce-scatter onto a tile atom.
module @m6 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<8xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <2, 4>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs5 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 2, 4>)
  %rhs6 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f9 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <4, 1>
  %lhs7 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 4, 1>)
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs8 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %map = axis.map %lhs5, %lhs7 to %rhs6, %rhs8 : [!axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<2>, !axis.factor_group<4>]
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = tensor.empty() : tensor<8xi8>
  %h = distributed.Collective %in : tensor<8xi8> on %mesh_in : !axis.factor_group<2> to tensor<4xi8> on %mesh_out : !axis.factor_group<2> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// The digit is not reduced but only slices a replicated tile atom: a different key.
module @m7 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<8xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <2, 4>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs5 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 2, 4>)
  %rhs6 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f9 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <4, 1>
  %lhs7 = axis.product (%f9 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 4, 1>)
  %f10 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs8 = axis.product (%f10 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs11 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rep14 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f15 = axis.factor %rep14 : !distributed.replication_axis<2> <2, 1>
  %rhs12 = axis.product (%f15 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %map = axis.map %lhs5, %lhs7, %lhs11 to %rhs6, %rhs8, %rhs12 : [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xi8>
  %h = distributed.Collective %in : tensor<8xi8> on %mesh_in : !axis.factor_group<2> to tensor<4xi8> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// An all-reduce digit beside a digit that only slices a tile atom.
module @m10 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10, 5.000000e+10], axis_latencies = [1.000000e-06, 1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<8xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <2, 4>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 2, 4>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <4, 1>
  %lhs9 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 4, 1>)
  %f12 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs10 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %rep15 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f16 = axis.factor %rep15 : !distributed.replication_axis<2> <2, 1>
  %lhs13 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs14 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f20 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs18 = axis.product (%f20 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %rep21 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f22 = axis.factor %rep21 : !distributed.replication_axis<2> <2, 1>
  %rhs19 = axis.product (%f22 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %map = axis.map %lhs7, %lhs9, %lhs13, %lhs18 to %rhs8, %rhs10, %rhs14, %rhs19 : [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>, !axis.factor_group<2>]
  %f23 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %red0 = axis.product (%f23 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %in = tensor.empty() : tensor<8xi8>
  %h = distributed.Collective %in : tensor<8xi8> on %mesh_in : !axis.factor_group<4> to tensor<4xi8> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// The second digit is reduced as well, a different reduced digit: a different key.
module @m11 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10, 5.000000e+10], axis_latencies = [1.000000e-06, 1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<8xi8> 0
  %to0 = axis.getaxis tensor<4xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f2 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f4 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f5 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <2, 4>
  %f6 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs7 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 2, 4>)
  %rhs8 = axis.product (%f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<8xi8>, 0> <4, 1>
  %lhs9 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<8xi8>, 0>, 4, 1>)
  %f12 = axis.factor %to0 : !axis.shape_axis<tensor<4xi8>, 0> <4, 1>
  %rhs10 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<4xi8>, 0>, 4, 1>)
  %rep15 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %f16 = axis.factor %rep15 : !distributed.replication_axis<2> <2, 1>
  %lhs13 = axis.product (%f16 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f17 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %rhs14 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %map = axis.map %lhs7, %lhs9, %lhs13 to %rhs8, %rhs10, %rhs14 : [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<2>, !axis.factor_group<4>, !axis.factor_group<2>]
  %f18 = axis.factor %p0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %f19 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %red0 = axis.product (%f18 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %f19 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = tensor.empty() : tensor<8xi8>
  %h = distributed.Collective %in : tensor<8xi8> on %mesh_in : !axis.factor_group<4> to tensor<4xi8> on %mesh_out : !axis.factor_group<4> reduces (%red0 : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%l: tensor<i8>, %r: tensor<i8>):
    %s = stablehlo.add %l, %r : tensor<i8>
    stablehlo.return %s : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4xi8>> -> tensor<4xi8>
}
// -----

// An indivisible piece of a mesh digit of extent 2 and a local 3.
module @m8 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<3xi8> 0
  %to0 = axis.getaxis tensor<3xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<3xi8>, 0> <3, 1>
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<3xi8>, 0> <3, 1>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs7 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f4 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 3, 1>)
  %rhs8 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 3, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<3xi8>, 0> <1, 1>
  %lhs9 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 1, 1>)
  %f12 = axis.factor %to0 : !axis.shape_axis<tensor<3xi8>, 0> <1, 1>
  %rhs10 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<3xi8>, 0>, 1, 1>)
  %map = axis.map %lhs7, %lhs9 to %rhs8, %rhs10 : [!axis.factor_group<6>, !axis.factor_group<1>] [!axis.factor_group<6>, !axis.factor_group<1>]
  %in = tensor.empty() : tensor<3xi8>
  %h = distributed.Collective %in : tensor<3xi8> on %mesh_in : !axis.factor_group<2> to tensor<3xi8> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xi8>> -> tensor<3xi8>
}
// -----

// The piece holds a local 5: a different key.
module @m9 {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [5.000000e+10], axis_latencies = [1.000000e-06], launch_latency = 5.000000e-06}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %ti0 = axis.getaxis tensor<5xi8> 0
  %to0 = axis.getaxis tensor<5xi8> 0
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %f4 = axis.factor %ti0 : !axis.shape_axis<tensor<5xi8>, 0> <5, 1>
  %f5 = axis.factor %to0 : !axis.shape_axis<tensor<5xi8>, 0> <5, 1>
  %f6 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %lhs7 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %f4 : !axis.axis_factor<!axis.shape_axis<tensor<5xi8>, 0>, 5, 1>)
  %rhs8 = axis.product (%f5 : !axis.axis_factor<!axis.shape_axis<tensor<5xi8>, 0>, 5, 1>, %f6 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %f11 = axis.factor %ti0 : !axis.shape_axis<tensor<5xi8>, 0> <1, 1>
  %lhs9 = axis.product (%f11 : !axis.axis_factor<!axis.shape_axis<tensor<5xi8>, 0>, 1, 1>)
  %f12 = axis.factor %to0 : !axis.shape_axis<tensor<5xi8>, 0> <1, 1>
  %rhs10 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<5xi8>, 0>, 1, 1>)
  %map = axis.map %lhs7, %lhs9 to %rhs8, %rhs10 : [!axis.factor_group<10>, !axis.factor_group<1>] [!axis.factor_group<10>, !axis.factor_group<1>]
  %in = tensor.empty() : tensor<5xi8>
  %h = distributed.Collective %in : tensor<5xi8> on %mesh_in : !axis.factor_group<2> to tensor<5xi8> on %mesh_out : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<5xi8>> -> tensor<5xi8>
}

