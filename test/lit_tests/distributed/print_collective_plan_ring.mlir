// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan=chain=true %s 2>&1 >/dev/null | FileCheck %s

// The collective decomposer prices its steps by the mesh's axis topologies
// (CollectiveCost.h R1..R3) and pools atoms of a ring or line axis into one
// step only when they form a contiguous run of strides.

// An all-gather over the stride-1 digit of a ring of 4: the pair is an open
// group, so its volume is twice a switch's (2 * 1000 bytes).
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.1(x2)
// CHECK-NEXT: payload: 1000 -> 2000
// CHECK-NEXT: latency: 6000
// CHECK-NEXT: V: [2000]
module @ring_pair_gather {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"]}
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %in0 = axis.getaxis tensor<1000xi8> 0
  %out0 = axis.getaxis tensor<2000xi8> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<1000xi8>, 0> <1000, 1>
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<2000xi8>, 0> <2000, 1>
  %r = axis.factor %rep : !distributed.replication_axis<2> <2, 1>
  %lhs0 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<1000xi8>, 0>, 1000, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<2000xi8>, 0>, 2000, 1>)
  %lhs1 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs1 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %lhs2 = axis.product (%r : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<1000xi8>
  %h = distributed.Collective %local : tensor<1000xi8> on %mesh : !axis.factor_group<4> to tensor<2000xi8> on %mesh : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000xi8>> -> tensor<2000xi8>
}

// -----

// The same all-gather on a switch axis moves the switch volume.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.1(x2)
// CHECK-NEXT: payload: 1000 -> 2000
// CHECK-NEXT: latency: 6000
// CHECK-NEXT: V: [1000]
module @negative_switch_pair_gather {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["switch"]}
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 2>
  %b = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %in0 = axis.getaxis tensor<1000xi8> 0
  %out0 = axis.getaxis tensor<2000xi8> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<1000xi8>, 0> <1000, 1>
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<2000xi8>, 0> <2000, 1>
  %r = axis.factor %rep : !distributed.replication_axis<2> <2, 1>
  %lhs0 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<1000xi8>, 0>, 1000, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<2000xi8>, 0>, 2000, 1>)
  %lhs1 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs1 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %lhs2 = axis.product (%r : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<1000xi8>
  %h = distributed.Collective %local : tensor<1000xi8> on %mesh : !axis.factor_group<4> to tensor<2000xi8> on %mesh : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000xi8>> -> tensor<2000xi8>
}

// -----

// An all-gather over the stride-4 and stride-1 digits of a ring of 8: the two
// are not a contiguous run, so each is its own step.
// CHECK: chain: 2 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.{{[02]}}(x2){{$}}
// CHECK: step 1: all-gather
// CHECK-NEXT: atoms: axis0.{{[02]}}(x2){{$}}
module @ring_of_8_gather_not_pooled {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["ring"]}
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<8, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 4>
  %b = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 2>
  %c = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rep_a = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep_c = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %in0 = axis.getaxis tensor<16xi8> 0
  %out0 = axis.getaxis tensor<64xi8> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<16xi8>, 0> <16, 1>
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<64xi8>, 0> <64, 1>
  %r_a = axis.factor %rep_a : !distributed.replication_axis<2> <2, 1>
  %r_c = axis.factor %rep_c : !distributed.replication_axis<2> <2, 1>
  %lhs0 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 16, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 64, 1>)
  %lhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %rhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %lhs2 = axis.product (%r_a : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %lhs3 = axis.product (%r_c : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<16xi8>
  %h = distributed.Collective %local : tensor<16xi8> on %mesh : !axis.factor_group<8> to tensor<64xi8> on %mesh : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xi8>> -> tensor<64xi8>
}

// -----

// The same all-gather on a switch of 8 is one pooled step, one launch for
// both digits.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.0(x2) axis0.2(x2)
module @negative_switch_of_8_gather_pooled {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = ["switch"]}
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<8, 1>
  %a = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 4>
  %b = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 2>
  %c = axis.factor %p : !distributed.physical_comm_axis<8, 1> <2, 1>
  %mesh = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>, %c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %rep_a = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep_c = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %in0 = axis.getaxis tensor<16xi8> 0
  %out0 = axis.getaxis tensor<64xi8> 0
  %in0_f = axis.factor %in0 : !axis.shape_axis<tensor<16xi8>, 0> <16, 1>
  %out0_f = axis.factor %out0 : !axis.shape_axis<tensor<64xi8>, 0> <64, 1>
  %r_a = axis.factor %rep_a : !distributed.replication_axis<2> <2, 1>
  %r_c = axis.factor %rep_c : !distributed.replication_axis<2> <2, 1>
  %lhs0 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>, %c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>, %in0_f : !axis.axis_factor<!axis.shape_axis<tensor<16xi8>, 0>, 16, 1>)
  %rhs0 = axis.product (%out0_f : !axis.axis_factor<!axis.shape_axis<tensor<64xi8>, 0>, 64, 1>)
  %lhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %rhs1 = axis.product (%b : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 2>)
  %lhs2 = axis.product (%r_a : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%a : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 4>)
  %lhs3 = axis.product (%r_c : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs3 = axis.product (%c : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3 to %rhs0, %rhs1, %rhs2, %rhs3 : [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<64>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %local = tensor.empty() : tensor<16xi8>
  %h = distributed.Collective %local : tensor<16xi8> on %mesh : !axis.factor_group<8> to tensor<64xi8> on %mesh : !axis.factor_group<8> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<64xi8>> -> tensor<64xi8>
}
