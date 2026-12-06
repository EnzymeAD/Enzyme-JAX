// RUN: enzymexlamlir-opt --split-input-file --distributed-atomize-collectives --distributed-print-collective-plan=chain=true %s 2>&1 >/dev/null | FileCheck %s

// On a mesh with collective_groups, the collective decomposer realizes a step
// whose group the runtime does not run over the whole ring it lies on, and
// prices it as the collective it emits there (CollectiveCost.h, "Groups the
// runtime does not run"), and a permute between unlinked chips as exchanges
// (swapFootprint). The collective cases are a ring of 4 cut into two pair
// digits, with a payload S of 1e6 bytes; the strided pair {0, 2} is no group
// of linked chips. Prices per R1..R3: an ideal relay of the strided pair would
// move 2 S. The permute cases are a 4x4 torus with a payload of 32 bytes.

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

// -----

// A 4x4 torus (two rings of 4). A permute swapping the row and column pair
// digits sends device (r, c) to (c, r): diagonal pairs, which no link joins.
// It runs as three all-to-alls through a scratch split, over the row pair, the
// column pair and the row pair, each a linked pair: S each, three launches.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: permute
// CHECK-NEXT: realization: exchanges
// CHECK-NEXT: atoms: axis0.1(x2) axis1.1(x2)
// CHECK-NEXT: parts: all-to-all axis0.1(x2); all-to-all axis1.1(x2); all-to-all axis0.1(x2);
// CHECK-NEXT: payload: 32 -> 32
// CHECK-NEXT: latency: 18000
// CHECK-NEXT: V: [64, 32]
module @permute_swap_row_and_column_pairs {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// Swapping the two digits of one ring of 4 moves rows 1 and 2, which are
// linked: the permute runs as it is.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: permute
// CHECK-NEXT: atoms: axis0.0(x2) axis0.1(x2)
// CHECK-NEXT: payload: 32 -> 32
module @negative_permute_swap_within_row_ring {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs2 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs3 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs3 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %lhs4 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs4 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// Swapping the strided row digit with the column pair: the exchange over the
// strided digit is itself carried over the row ring on slots, and the cheaper
// linked column pair is the digit exchanged twice.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: permute
// CHECK-NEXT: realization: exchanges
// CHECK-NEXT: atoms: axis0.0(x2) axis1.1(x2)
// CHECK-NEXT: parts: all-to-all axis1.1(x2); all-to-all enclosing-slots axis0.0(x2); all-to-all axis1.1(x2);
module @permute_swap_strided_row_with_column {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs3 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs3 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// With linked_permutes = false every permute runs as it is.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: permute
// CHECK-NEXT: atoms: axis0.1(x2) axis1.1(x2)
// CHECK-NEXT: payload: 32 -> 32
module @negative_permute_without_linked_permutes {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {linked_permutes = false}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs3 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %lhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs4 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}

// -----

// A cycle of three digits takes four exchanges, the cheapest atom's at both
// ends.
// CHECK: chain: 1 steps
// CHECK-NEXT: step 0: permute
// CHECK-NEXT: realization: exchanges
// CHECK-NEXT: atoms: axis0.1(x2) axis1.0(x2) axis1.1(x2)
// CHECK-NEXT: parts: all-to-all axis0.1(x2); all-to-all axis1.1(x2); all-to-all enclosing-slots axis1.0(x2); all-to-all axis0.1(x2);
module @permute_cycle_of_three {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring", "ring"], collective_groups = {}}
  func.func @main() { return }
  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>
  %rhi = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 2>
  %rlo = axis.factor %p0 : !distributed.physical_comm_axis<4, 4> <2, 1>
  %chi = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 2>
  %clo = axis.factor %p1 : !distributed.physical_comm_axis<4, 1> <2, 1>
  %ti0 = axis.getaxis tensor<8xf32> 0
  %to0 = axis.getaxis tensor<8xf32> 0
  %meshp = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>, %rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>, %chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>, %clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %x1 = axis.factor %ti0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs0 = axis.product (%x1 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %x2 = axis.factor %to0 : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs0 = axis.product (%x2 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %lhs1 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %rhs1 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %lhs2 = axis.product (%clo : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %rhs2 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %lhs3 = axis.product (%chi : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %rhs3 = axis.product (%rlo : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 1>)
  %lhs4 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %rhs4 = axis.product (%rhi : !axis.axis_factor<!distributed.physical_comm_axis<4, 4>, 2, 2>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4 : [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<8>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]
  %in = tensor.empty() : tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %meshp : !axis.factor_group<16> to tensor<8xf32> on %meshp : !axis.factor_group<16> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
}
