// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan=chain=true %s 2>&1 >/dev/null | FileCheck %s

// On a mesh with collective_groups, the collective decomposer realizes a step
// whose group the runtime does not run over the whole ring it lies on, and
// prices it as the collective it emits there (CollectiveCost.h, "Groups the
// runtime does not run"). Each case is a ring of 4 cut into two pair digits,
// with a payload S of 1e6 bytes; the strided pair {0, 2} is no group of linked
// chips. Prices per R1..R3: an ideal relay of the strided pair would move 2 S.

// An all-gather over the strided pair gathers over the ring and keeps its own
// coset: the ring's gather volume, 3 S.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: realization: enclosing-gather
// CHECK-NEXT: atoms: axis0.0(x2)
// CHECK-NEXT: payload: 1000000 -> 2000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [3e+06]
module @gather_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<2000000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<2000000xi8>, 0> <2000000, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<2000000xi8>, 0>, 2000000, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<2000000xi8> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000000xi8>> -> tensor<2000000xi8>
}

// -----

// An all-reduce over the strided pair runs over the ring on two slots, 2 S:
// halving-doubling moves 2 (n - 1) / n of that, 3 S.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-reduce
// CHECK-NEXT: realization: enclosing-slots
// CHECK-NEXT: atoms: axis0.0(x2)
// CHECK-NEXT: payload: 1000000 -> 1000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [3e+06]
module @all_reduce_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<1000000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %red = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<1000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<1000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<1000000xi8> on %meshp : !axis.factor_group<4> reduces (%red : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<i8>, %b: tensor<i8>):
    %r = stablehlo.add %a, %b : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<1000000xi8>> -> tensor<1000000xi8>
}

// -----

// A reduce-scatter over the strided pair scatters two slots over the ring:
// (n - 1) / n of 2 S, 1.5 S.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: reduce-scatter
// CHECK-NEXT: realization: enclosing-slots
// CHECK-NEXT: atoms: axis0.0(x2)
// CHECK-NEXT: payload: 1000000 -> 500000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [1.5e+06]
module @reduce_scatter_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<500000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %red = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<500000xi8>, 0> <500000, 1>
  %rhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x2 : !axis.axis_factor<!axis.shape_axis<tensor<500000xi8>, 0>, 500000, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1 to %rhs0, %rhs1 : [!axis.factor_group<1000000>, !axis.factor_group<2>] [!axis.factor_group<1000000>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<500000xi8> on %meshp : !axis.factor_group<4> reduces (%red : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<i8>, %b: tensor<i8>):
    %r = stablehlo.add %a, %b : tensor<i8>
    stablehlo.return %r : tensor<i8>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<500000xi8>> -> tensor<500000xi8>
}

// -----

// An all-to-all over the strided pair exchanges two slots over the ring, the
// whole-ring all-to-all's 4/3 of (n - 1) / n of 2 S, 2 S. It beats the gather
// and slice the decomposer also offers (3 S).
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-to-all
// CHECK-NEXT: realization: enclosing-slots
// CHECK-NEXT: atoms: axis0.0(x2)
// CHECK-NEXT: payload: 1000000 -> 1000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [2e+06]
module @all_to_all_strided_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000x1xi8> 0
  %ti1 = axis.getaxis tensor<1000000x1xi8> 1
  %to0 = axis.getaxis tensor<500000x2xi8> 0
  %to1 = axis.getaxis tensor<500000x2xi8> 1
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000x1xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000x1xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<500000x2xi8>, 0> <500000, 1>
  %rhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x2 : !axis.axis_factor<!axis.shape_axis<tensor<500000x2xi8>, 0>, 500000, 1>)
  %lhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %x3 = axis.factor %to1 : !axis.shape_axis<tensor<500000x2xi8>, 1> <2, 1>
  %rhs1 = axis.product (%x3 : !axis.axis_factor<!axis.shape_axis<tensor<500000x2xi8>, 1>, 2, 1>)
  %lhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<1000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<1000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000x1xi8>
  %h = distributed.Collective %in : tensor<1000000x1xi8> on %meshp : !axis.factor_group<4> to tensor<500000x2xi8> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<500000x2xi8>> -> tensor<500000x2xi8>
}

// -----

// The linked pair {0, 1} is a group the runtime runs: a plain step at the
// open pair's 2 S.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.1(x2)
// CHECK-NEXT: payload: 1000000 -> 2000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [2e+06]
module @negative_gather_linked_pair {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<2000000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<2000000xi8>, 0> <2000000, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<2000000xi8>, 0>, 2000000, 1>)
  %lhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<2000000xi8> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000000xi8>> -> tensor<2000000xi8>
}

// -----

// Without collective_groups every group runs: the strided pair is a plain
// step at R3's relay price, 2 S.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: atoms: axis0.0(x2)
// CHECK-NEXT: payload: 1000000 -> 2000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [2e+06]
module @negative_gather_strided_pair_without_rule {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"]}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<2000000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<2000000xi8>, 0> <2000000, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<2000000xi8>, 0>, 2000000, 1>)
  %lhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs1 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<2000000xi8> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000000xi8>> -> tensor<2000000xi8>
}

// -----

// With linked_pairs = false even the linked pair is carried over the ring.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: all-gather
// CHECK-NEXT: realization: enclosing-gather
// CHECK-NEXT: atoms: axis0.1(x2)
// CHECK-NEXT: payload: 1000000 -> 2000000
// CHECK-NEXT: latency:
// CHECK-NEXT: V: [3e+06]
module @gather_linked_pair_without_linked_pairs {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {linked_pairs = false}}
  func.func @main() { return }
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  %hi = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %lo = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<1000000xi8> 0
  %to0 = axis.getaxis tensor<2000000xi8> 0
  %meshp = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<1000000xi8>, 0> <1000000, 1>
  %lhs0 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>, %x1 : !axis.axis_factor<!axis.shape_axis<tensor<1000000xi8>, 0>, 1000000, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<2000000xi8>, 0> <2000000, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<2000000xi8>, 0>, 2000000, 1>)
  %lhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs1 = axis.product (%hi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rep3 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %x3 = axis.factor %rep3 : !distributed.replication_axis<2> <2, 1>
  %lhs2 = axis.product (%x3 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs2 = axis.product (%lo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<2000000>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<1000000xi8>
  %h = distributed.Collective %in : tensor<1000000xi8> on %meshp : !axis.factor_group<4> to tensor<2000000xi8> on %meshp : !axis.factor_group<4> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<2000000xi8>> -> tensor<2000000xi8>
}
