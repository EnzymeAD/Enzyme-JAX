// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan="chain=true grouped-steps=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=GROUPED
// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan="chain=true grouped-steps=false" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PLAIN

// Every mesh declares 10 bytes/ns links (5 on a second axis), 1000ns launch and
// 1000ns round latency. Chains are in execution order; PLAIN is the same input
// without grouped-steps.

// Two independent all-to-all atoms of one axis merge into one all-to-all (3205 against 4204).
// GROUPED: chain: 1 steps, total duration 3205
// GROUPED-NEXT: step 0: all-to-all
// GROUPED-NEXT: atoms: axis0.0(x2) axis0.1(x2)
// PLAIN: chain: 2 steps, total duration 4204
module @group_tile_to_tile_pair {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<4x512xi8> 0
  %ti1 = axis.getaxis tensor<4x512xi8> 1
  %to0 = axis.getaxis tensor<512x4xi8> 0
  %to1 = axis.getaxis tensor<512x4xi8> 1
  %m1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %m2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%m1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %m2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %m3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %m4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%m3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %m4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %t1 = axis.factor %ti0 : !axis.shape_axis<tensor<4x512xi8>, 0> <2, 2>
  %t2 = axis.factor %ti0 : !axis.shape_axis<tensor<4x512xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t1 : !axis.axis_factor<!axis.shape_axis<tensor<4x512xi8>, 0>, 2, 2>, %t2 : !axis.axis_factor<!axis.shape_axis<tensor<4x512xi8>, 0>, 2, 1>)
  %m5 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %m6 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%m5 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %m6 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %m7 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %m8 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs1 = axis.product (%m7 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %m8 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<512x4xi8>, 1> <2, 2>
  %o2 = axis.factor %to1 : !axis.shape_axis<tensor<512x4xi8>, 1> <2, 1>
  %rhs1 = axis.product (%o1 : !axis.axis_factor<!axis.shape_axis<tensor<512x4xi8>, 1>, 2, 2>, %o2 : !axis.axis_factor<!axis.shape_axis<tensor<512x4xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<4x512xi8>, 1> <512, 1>
  %lhs2 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<4x512xi8>, 1>, 512, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<512x4xi8>, 0> <512, 1>
  %rhs2 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<512x4xi8>, 0>, 512, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<512>] [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<512>]

  %in = tensor.empty() : tensor<4x512xi8>
  %h = distributed.Collective %in : tensor<4x512xi8> on %mesh_in : !axis.factor_group<4> to tensor<512x4xi8> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<512x4xi8>> -> tensor<512x4xi8>
}

// -----

// A dependent pair stays two all-to-alls when they beat one grouped gather (4820 against 5458).
// GROUPED: chain: 2 steps, total duration 4820
// GROUPED-NEXT: step 0: all-to-all
// GROUPED-NEXT: atoms: axis0.1(x2)
// GROUPED: step 1: all-to-all
// GROUPED-NEXT: atoms: axis0.0(x2)
module @no_group_dependent_pair_all_to_all_cheaper {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<2x4096xi8> 0
  %ti1 = axis.getaxis tensor<2x4096xi8> 1
  %to0 = axis.getaxis tensor<4096x2xi8> 0
  %to1 = axis.getaxis tensor<4096x2xi8> 1
  %a1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%a1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %a2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%a2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %t0 = axis.factor %ti0 : !axis.shape_axis<tensor<2x4096xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t0 : !axis.axis_factor<!axis.shape_axis<tensor<2x4096xi8>, 0>, 2, 1>)
  %b3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%b3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %b4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs1 = axis.product (%b4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %a3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%a3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %a4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lhs2 = axis.product (%a4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<4096x2xi8>, 1> <2, 1>
  %rhs2 = axis.product (%o1 : !axis.axis_factor<!axis.shape_axis<tensor<4096x2xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<2x4096xi8>, 1> <4096, 1>
  %lhs3 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<2x4096xi8>, 1>, 4096, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<4096x2xi8>, 0> <4096, 1>
  %rhs3 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<4096x2xi8>, 0>, 4096, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4096>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4096>]

  %in = tensor.empty() : tensor<2x4096xi8>
  %h = distributed.Collective %in : tensor<2x4096xi8> on %mesh_in : !axis.factor_group<4> to tensor<4096x2xi8> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4096x2xi8>> -> tensor<4096x2xi8>
}

// -----

// A dependent pair is gathered as one group, then sliced for free (3002 against 4000 for two all-to-alls).
// GROUPED: chain: 3 steps, total duration 3002
// GROUPED-NEXT: step 0: all-gather
// GROUPED-NEXT: atoms: axis0.0(x2) axis0.1(x2)
// GROUPED: step 1: local-slice
// GROUPED: step 2: local-slice
// PLAIN: chain: 2 steps, total duration 4000
module @group_dependent_pair_gathered {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %ti0 = axis.getaxis tensor<2x4xi8> 0
  %ti1 = axis.getaxis tensor<2x4xi8> 1
  %to0 = axis.getaxis tensor<4x2xi8> 0
  %to1 = axis.getaxis tensor<4x2xi8> 1
  %a1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b1 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%a1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %a2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b2 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%a2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %t0 = axis.factor %ti0 : !axis.shape_axis<tensor<2x4xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t0 : !axis.axis_factor<!axis.shape_axis<tensor<2x4xi8>, 0>, 2, 1>)
  %b3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%b3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %b4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs1 = axis.product (%b4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %a3 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %rhs1 = axis.product (%a3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %a4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lhs2 = axis.product (%a4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<4x2xi8>, 1> <2, 1>
  %rhs2 = axis.product (%o1 : !axis.axis_factor<!axis.shape_axis<tensor<4x2xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<2x4xi8>, 1> <4, 1>
  %lhs3 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<2x4xi8>, 1>, 4, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<4x2xi8>, 0> <4, 1>
  %rhs3 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<4x2xi8>, 0>, 4, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<4>]

  %in = tensor.empty() : tensor<2x4xi8>
  %h = distributed.Collective %in : tensor<2x4xi8> on %mesh_in : !axis.factor_group<4> to tensor<4x2xi8> on %mesh_out : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<4x2xi8>> -> tensor<4x2xi8>
}

// -----

// An all-to-all group whose extent product does not divide the element count is not offered (24000 rather than 23000).
// GROUPED: chain: 4 steps, total duration 24000
// GROUPED-NEXT: step 0: reduce-scatter
// GROUPED: step 1: all-to-all
// GROUPED-NEXT: atoms: axis1.0(x2)
// GROUPED: step 2: all-to-all
// GROUPED-NEXT: atoms: axis1.1(x2)
// GROUPED: step 3: all-gather
module @no_group_nondividing_product {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 5.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<4x20001xi8> 0
  %ti1 = axis.getaxis tensor<4x20001xi8> 1
  %to0 = axis.getaxis tensor<20001x4xi8> 0
  %to1 = axis.getaxis tensor<20001x4xi8> 1
  %r1 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %a1 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b1 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_in = axis.product (%r1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %a1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %r2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %a2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b2 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh_out = axis.product (%r2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>, %a2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %r3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %red0 = axis.product (%r3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %t1 = axis.factor %ti0 : !axis.shape_axis<tensor<4x20001xi8>, 0> <2, 2>
  %t2 = axis.factor %ti0 : !axis.shape_axis<tensor<4x20001xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t1 : !axis.axis_factor<!axis.shape_axis<tensor<4x20001xi8>, 0>, 2, 2>, %t2 : !axis.axis_factor<!axis.shape_axis<tensor<4x20001xi8>, 0>, 2, 1>)
  %a3 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b3 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %rhs0 = axis.product (%a3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b3 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %a4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b4 = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %lhs1 = axis.product (%a4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<20001x4xi8>, 1> <2, 2>
  %o2 = axis.factor %to1 : !axis.shape_axis<tensor<20001x4xi8>, 1> <2, 1>
  %rhs1 = axis.product (%o1 : !axis.axis_factor<!axis.shape_axis<tensor<20001x4xi8>, 1>, 2, 2>, %o2 : !axis.axis_factor<!axis.shape_axis<tensor<20001x4xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<4x20001xi8>, 1> <20001, 1>
  %lhs2 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<4x20001xi8>, 1>, 20001, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<20001x4xi8>, 0> <20001, 1>
  %rhs2 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<20001x4xi8>, 0>, 20001, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 4> <2, 1>
  %rhs3 = axis.product (%r4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<20001>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<20001>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<4x20001xi8>
  %h = distributed.Collective %in : tensor<4x20001xi8> on %mesh_in : !axis.factor_group<8> to tensor<20001x4xi8> on %mesh_out : !axis.factor_group<8> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<i8>, %rhs_v: tensor<i8>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<20001x4xi8>> -> tensor<20001x4xi8>
}

// -----

// A digit moves from atom A to atom B (gather A, then a free slice onto B) and an unrelated gather C shares the axis. At 65536 B the slice shrinks the payload the second gather moves, so the chain gathers A, slices, then gathers C; one gather over {A, C} would be dearer.
// GROUPED: chain: 3 steps, total duration 17108
// GROUPED-NEXT: step 0: all-gather
// GROUPED-NEXT: atoms: axis0.0(x2)
// GROUPED: step 1: local-slice
// GROUPED-NEXT: atoms: axis0.1(x2)
// GROUPED: step 2: all-gather
// GROUPED-NEXT: atoms: axis0.2(x2)
// PLAIN: chain: 3 steps, total duration 17108
module @gather_unblocks_slice_not_grouped {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %repa = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %repc = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %repb = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<65536xi8> 0
  %to0 = axis.getaxis tensor<131072xi8> 0
  %in_a = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %in_b = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %in_c = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_in = axis.product (%in_a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %in_b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %in_c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %out_a = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %out_b = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %out_c = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_out = axis.product (%out_a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %out_b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %out_c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %l0 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %lhs0 = axis.product (%l0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %r0 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %rhs0 = axis.product (%r0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %l1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %lhs1 = axis.product (%l1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %x1 = axis.factor %repa : !distributed.replication_axis<2> <2, 1>
  %rhs1 = axis.product (%x1 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %x2 = axis.factor %repb : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x2 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %rhs2 = axis.product (%r2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %l3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %lhs3 = axis.product (%l3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %g3 = axis.factor %to0 : !axis.shape_axis<tensor<131072xi8>, 0> <2, 65536>
  %rhs3 = axis.product (%g3 : !axis.axis_factor<!axis.shape_axis<tensor<131072xi8>, 0>, 2, 65536>)
  %x4 = axis.factor %repc : !distributed.replication_axis<2> <2, 1>
  %lhs4 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r4 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %rhs4 = axis.product (%r4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %t5 = axis.factor %ti0 : !axis.shape_axis<tensor<65536xi8>, 0> <65536, 1>
  %lhs5 = axis.product (%t5 : !axis.axis_factor<!axis.shape_axis<tensor<65536xi8>, 0>, 65536, 1>)
  %t6 = axis.factor %to0 : !axis.shape_axis<tensor<131072xi8>, 0> <65536, 1>
  %rhs5 = axis.product (%t6 : !axis.axis_factor<!axis.shape_axis<tensor<131072xi8>, 0>, 65536, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4, %lhs5 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4, %rhs5 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<65536>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<65536>]
  %in = tensor.empty() : tensor<65536xi8>
  %h = distributed.Collective %in : tensor<65536xi8> on %mesh_in : !axis.factor_group<8> to tensor<131072xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<131072xi8>> -> tensor<131072xi8>
}

// -----

// The same relayout at 8192 B: a single launch for the gather of A and C beats the slice's saving, so the two gathers are one step and the slice follows.
// GROUPED: chain: 2 steps, total duration 5458
// GROUPED-NEXT: step 0: all-gather
// GROUPED-NEXT: atoms: axis0.0(x2) axis0.2(x2)
// GROUPED: step 1: local-slice
// GROUPED-NEXT: atoms: axis0.1(x2)
// PLAIN: chain: 3 steps, total duration 5638
module @gather_unblocks_slice_grouped {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_bandwidths = [1.0e10], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 1>
  %repa = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %repc = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %repb = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<8192xi8> 0
  %to0 = axis.getaxis tensor<16384xi8> 0
  %in_a = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %in_b = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %in_c = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_in = axis.product (%in_a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %in_b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %in_c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %out_a = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %out_b = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %out_c = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh_out = axis.product (%out_a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %out_b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %out_c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %l0 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %lhs0 = axis.product (%l0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %r0 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %rhs0 = axis.product (%r0 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %l1 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 2>
  %lhs1 = axis.product (%l1 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %x1 = axis.factor %repa : !distributed.replication_axis<2> <2, 1>
  %rhs1 = axis.product (%x1 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %x2 = axis.factor %repb : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x2 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r2 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 4>
  %rhs2 = axis.product (%r2 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %l3 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %lhs3 = axis.product (%l3 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %g3 = axis.factor %to0 : !axis.shape_axis<tensor<16384xi8>, 0> <2, 8192>
  %rhs3 = axis.product (%g3 : !axis.axis_factor<!axis.shape_axis<tensor<16384xi8>, 0>, 2, 8192>)
  %x4 = axis.factor %repc : !distributed.replication_axis<2> <2, 1>
  %lhs4 = axis.product (%x4 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r4 = axis.factor %p0 : !distributed.physical_comm_axis<8, 1> <2, 1>
  %rhs4 = axis.product (%r4 : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %t5 = axis.factor %ti0 : !axis.shape_axis<tensor<8192xi8>, 0> <8192, 1>
  %lhs5 = axis.product (%t5 : !axis.axis_factor<!axis.shape_axis<tensor<8192xi8>, 0>, 8192, 1>)
  %t6 = axis.factor %to0 : !axis.shape_axis<tensor<16384xi8>, 0> <8192, 1>
  %rhs5 = axis.product (%t6 : !axis.axis_factor<!axis.shape_axis<tensor<16384xi8>, 0>, 8192, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4, %lhs5 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4, %rhs5 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8192>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8192>]
  %in = tensor.empty() : tensor<8192xi8>
  %h = distributed.Collective %in : tensor<8192xi8> on %mesh_in : !axis.factor_group<8> to tensor<16384xi8> on %mesh_out : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16384xi8>> -> tensor<16384xi8>
}

// -----

// Five ready atoms, past the subset limit, still merge into the maximal all-to-all.
// GROUPED: chain: 1 steps, total duration 14192
// GROUPED-NEXT: step 0: all-to-all
// GROUPED-NEXT: atoms: axis0.0(x2) axis0.1(x2) axis0.2(x2) axis0.3(x2) axis0.4(x2)
// PLAIN: chain: 5 steps, total duration 18190
module @group_beyond_subset_limit {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<32, 1>] {axis_bandwidths = [5.0e9], axis_latencies = [1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<32, 1>
  %ti0 = axis.getaxis tensor<32x512xi8> 0
  %ti1 = axis.getaxis tensor<32x512xi8> 1
  %to0 = axis.getaxis tensor<512x32xi8> 0
  %to1 = axis.getaxis tensor<512x32xi8> 1
  %a0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %a1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %a2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %a3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %a4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %mesh_in = axis.product (%a0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %a1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %a2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %a3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %a4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %b0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %b1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %b2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %b3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %b4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %mesh_out = axis.product (%b0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %b1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %b2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %b3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %b4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %t0 = axis.factor %ti0 : !axis.shape_axis<tensor<32x512xi8>, 0> <2, 16>
  %t1 = axis.factor %ti0 : !axis.shape_axis<tensor<32x512xi8>, 0> <2, 8>
  %t2 = axis.factor %ti0 : !axis.shape_axis<tensor<32x512xi8>, 0> <2, 4>
  %t3 = axis.factor %ti0 : !axis.shape_axis<tensor<32x512xi8>, 0> <2, 2>
  %t4 = axis.factor %ti0 : !axis.shape_axis<tensor<32x512xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t0 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 0>, 2, 16>, %t1 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 0>, 2, 8>, %t2 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 0>, 2, 4>, %t3 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 0>, 2, 2>, %t4 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 0>, 2, 1>)
  %c0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %c1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %c2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %c3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %c4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %rhs0 = axis.product (%c0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %c1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %c2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %c3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %c4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %d0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %d1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %d2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %d3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %d4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %lhs1 = axis.product (%d0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %d1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %d2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %d3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %d4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %o0 = axis.factor %to1 : !axis.shape_axis<tensor<512x32xi8>, 1> <2, 16>
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<512x32xi8>, 1> <2, 8>
  %o2 = axis.factor %to1 : !axis.shape_axis<tensor<512x32xi8>, 1> <2, 4>
  %o3 = axis.factor %to1 : !axis.shape_axis<tensor<512x32xi8>, 1> <2, 2>
  %o4 = axis.factor %to1 : !axis.shape_axis<tensor<512x32xi8>, 1> <2, 1>
  %rhs1 = axis.product (%o0 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 1>, 2, 16>, %o1 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 1>, 2, 8>, %o2 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 1>, 2, 4>, %o3 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 1>, 2, 2>, %o4 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<32x512xi8>, 1> <512, 1>
  %lhs2 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<32x512xi8>, 1>, 512, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<512x32xi8>, 0> <512, 1>
  %rhs2 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<512x32xi8>, 0>, 512, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<32>, !axis.factor_group<32>, !axis.factor_group<512>] [!axis.factor_group<32>, !axis.factor_group<32>, !axis.factor_group<512>]
  %in = tensor.empty() : tensor<32x512xi8>
  %h = distributed.Collective %in : tensor<32x512xi8> on %mesh_in : !axis.factor_group<32> to tensor<512x32xi8> on %mesh_out : !axis.factor_group<32> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<512x32xi8>> -> tensor<512x32xi8>
}

// -----

// Five ready atoms whose product divides no element count after a peel merge into the largest dividing group.
// GROUPED: chain: 4 steps, total duration 178009
// GROUPED-NEXT: step 0: reduce-scatter
// GROUPED: step 1: all-to-all
// GROUPED-NEXT: atoms: axis1.0(x2)
// GROUPED: step 2: all-to-all
// GROUPED-NEXT: atoms: axis1.1(x2) axis1.2(x2) axis1.3(x2) axis1.4(x2)
// GROUPED: step 3: all-gather
// PLAIN: chain: 7 steps, total duration 238014
module @group_largest_dividing_after_peel {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 32>, !distributed.physical_comm_axis<32, 1>] {axis_bandwidths = [1.0e10, 5.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 1.0e-6}

  func.func @main() {
    return
  }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 32>, !distributed.physical_comm_axis<32, 1>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<32x20001xi8> 0
  %ti1 = axis.getaxis tensor<32x20001xi8> 1
  %to0 = axis.getaxis tensor<20001x32xi8> 0
  %to1 = axis.getaxis tensor<20001x32xi8> 1
  %ar = axis.factor %p0 : !distributed.physical_comm_axis<2, 32> <2, 1>
  %a0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %a1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %a2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %a3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %a4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %mesh_in = axis.product (%ar : !axis.axis_factor<!distributed.physical_comm_axis<2, 32>, 2, 1>, %a0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %a1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %a2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %a3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %a4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %br = axis.factor %p0 : !distributed.physical_comm_axis<2, 32> <2, 1>
  %b0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %b1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %b2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %b3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %b4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %mesh_out = axis.product (%br : !axis.axis_factor<!distributed.physical_comm_axis<2, 32>, 2, 1>, %b0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %b1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %b2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %b3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %b4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %r3 = axis.factor %p0 : !distributed.physical_comm_axis<2, 32> <2, 1>
  %red0 = axis.product (%r3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 32>, 2, 1>)
  %t0 = axis.factor %ti0 : !axis.shape_axis<tensor<32x20001xi8>, 0> <2, 16>
  %t1 = axis.factor %ti0 : !axis.shape_axis<tensor<32x20001xi8>, 0> <2, 8>
  %t2 = axis.factor %ti0 : !axis.shape_axis<tensor<32x20001xi8>, 0> <2, 4>
  %t3 = axis.factor %ti0 : !axis.shape_axis<tensor<32x20001xi8>, 0> <2, 2>
  %t4 = axis.factor %ti0 : !axis.shape_axis<tensor<32x20001xi8>, 0> <2, 1>
  %lhs0 = axis.product (%t0 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 0>, 2, 16>, %t1 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 0>, 2, 8>, %t2 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 0>, 2, 4>, %t3 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 0>, 2, 2>, %t4 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 0>, 2, 1>)
  %c0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %c1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %c2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %c3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %c4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %rhs0 = axis.product (%c0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %c1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %c2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %c3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %c4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %d0 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %d1 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %d2 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %d3 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %d4 = axis.factor %p1 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %lhs1 = axis.product (%d0 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>, %d1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>, %d2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>, %d3 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>, %d4 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %o0 = axis.factor %to1 : !axis.shape_axis<tensor<20001x32xi8>, 1> <2, 16>
  %o1 = axis.factor %to1 : !axis.shape_axis<tensor<20001x32xi8>, 1> <2, 8>
  %o2 = axis.factor %to1 : !axis.shape_axis<tensor<20001x32xi8>, 1> <2, 4>
  %o3 = axis.factor %to1 : !axis.shape_axis<tensor<20001x32xi8>, 1> <2, 2>
  %o4 = axis.factor %to1 : !axis.shape_axis<tensor<20001x32xi8>, 1> <2, 1>
  %rhs1 = axis.product (%o0 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 1>, 2, 16>, %o1 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 1>, 2, 8>, %o2 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 1>, 2, 4>, %o3 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 1>, 2, 2>, %o4 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 1>, 2, 1>)
  %i1 = axis.factor %ti1 : !axis.shape_axis<tensor<32x20001xi8>, 1> <20001, 1>
  %lhs2 = axis.product (%i1 : !axis.axis_factor<!axis.shape_axis<tensor<32x20001xi8>, 1>, 20001, 1>)
  %i2 = axis.factor %to0 : !axis.shape_axis<tensor<20001x32xi8>, 0> <20001, 1>
  %rhs2 = axis.product (%i2 : !axis.axis_factor<!axis.shape_axis<tensor<20001x32xi8>, 0>, 20001, 1>)
  %f6 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f6 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %r4 = axis.factor %p0 : !distributed.physical_comm_axis<2, 32> <2, 1>
  %rhs3 = axis.product (%r4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 32>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<32>, !axis.factor_group<32>, !axis.factor_group<20001>, !axis.factor_group<2>] [!axis.factor_group<32>, !axis.factor_group<32>, !axis.factor_group<20001>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<32x20001xi8>
  %h = distributed.Collective %in : tensor<32x20001xi8> on %mesh_in : !axis.factor_group<64> to tensor<20001x32xi8> on %mesh_out : !axis.factor_group<64> reduces (%red0 : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%lhs_v: tensor<i8>, %rhs_v: tensor<i8>):
    %r = stablehlo.add %lhs_v, %rhs_v : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<20001x32xi8>> -> tensor<20001x32xi8>
}
