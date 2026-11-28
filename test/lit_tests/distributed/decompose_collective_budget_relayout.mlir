// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-print-collective-plan="chain=true bandwidths=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TRANSFER
// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-print-collective-plan="chain=true bandwidths=1 k-order=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TRANSFER
// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-print-collective-plan="chain=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LATENCY
// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-print-collective-plan="chain=true k-order=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LATENCY
// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-print-collective-plan="chain=true k-order=1 max-states=10" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TIGHT

// The narrowest budget (k-order=1), whose chain is chosen by a one-step
// lookahead over the orderer's candidates, prices a relayout the same as the
// exact search, whether transfer or latency dominates. Each pair of RUN lines
// checks that the exact and the k-order=1 chains have the same total duration.
//
// One axis of 32 devices, as five atoms of extent 2: two gather-then-slice
// gadgets (an atom whose tile digit moves to the next atom, which ends
// replicated) and one all-gather, over a 64 KiB payload. A gadget's all-to-all
// is ready only once the atom it moves to is gathered, so a single gather that
// readies it competes with a wide gather group that saves launches:
//   - bandwidth 1 (transfer-bound): gather the two ready-making atoms one at a
//     time, run one grouped all-to-all over both gadgets on the smaller
//     payload, gather the last atom;
//   - default bandwidth (latency-bound): one gather, then a two-atom gather
//     group before the same grouped all-to-all.
// TRANSFER: chain: {{[0-9]+}} steps, total duration 681360
// LATENCY: chain: {{[0-9]+}} steps, total duration 38039

// The lookahead's completions add their subtrees to the search's shared state
// count, so they can exceed a limit that the pruned DP alone fits in; the
// chain then falls back to the pruned DP's own. Here the pruned DP fits under
// a limit of 1 state and the lookahead needs 27, so a limit of 10 must still
// produce a chain: the pruned DP's, which costs more than the lookahead's
// 38039.
// TIGHT: chain: {{[0-9]+}} steps, total duration 45147

module @gather_slice_relayout {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<32, 1>]

  func.func @main() {
    return
  }

  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<32, 1>
  %rep0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rep2 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %ti0 = axis.getaxis tensor<16384xf32> 0
  %to0 = axis.getaxis tensor<16384x2x2x2xf32> 0
  %to1 = axis.getaxis tensor<16384x2x2x2xf32> 1
  %to2 = axis.getaxis tensor<16384x2x2x2xf32> 2
  %to3 = axis.getaxis tensor<16384x2x2x2xf32> 3
  %f1 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <32, 1>
  %mesh_in = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 32, 1>)
  %f2 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <32, 1>
  %mesh_out = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 32, 1>)
  %f3 = axis.factor %ti0 : !axis.shape_axis<tensor<16384xf32>, 0> <16384, 1>
  %lhs0 = axis.product (%f3 : !axis.axis_factor<!axis.shape_axis<tensor<16384xf32>, 0>, 16384, 1>)
  %f4 = axis.factor %to0 : !axis.shape_axis<tensor<16384x2x2x2xf32>, 0> <16384, 1>
  %rhs0 = axis.product (%f4 : !axis.axis_factor<!axis.shape_axis<tensor<16384x2x2x2xf32>, 0>, 16384, 1>)
  %f5 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %lhs1 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %f6 = axis.factor %to1 : !axis.shape_axis<tensor<16384x2x2x2xf32>, 1> <2, 1>
  %rhs1 = axis.product (%f6 : !axis.axis_factor<!axis.shape_axis<tensor<16384x2x2x2xf32>, 1>, 2, 1>)
  %f7 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %lhs2 = axis.product (%f7 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>)
  %f8 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 1>
  %rhs2 = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 1>)
  %f9 = axis.factor %rep0 : !distributed.replication_axis<2> <2, 1>
  %lhs3 = axis.product (%f9 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f10 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 2>
  %rhs3 = axis.product (%f10 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 2>)
  %f11 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %lhs4 = axis.product (%f11 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>)
  %f12 = axis.factor %to2 : !axis.shape_axis<tensor<16384x2x2x2xf32>, 2> <2, 1>
  %rhs4 = axis.product (%f12 : !axis.axis_factor<!axis.shape_axis<tensor<16384x2x2x2xf32>, 2>, 2, 1>)
  %f13 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %lhs5 = axis.product (%f13 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>)
  %f14 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 4>
  %rhs5 = axis.product (%f14 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 4>)
  %f15 = axis.factor %rep1 : !distributed.replication_axis<2> <2, 1>
  %lhs6 = axis.product (%f15 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f16 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 8>
  %rhs6 = axis.product (%f16 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 8>)
  %f17 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %lhs7 = axis.product (%f17 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>)
  %f18 = axis.factor %to3 : !axis.shape_axis<tensor<16384x2x2x2xf32>, 3> <2, 1>
  %rhs7 = axis.product (%f18 : !axis.axis_factor<!axis.shape_axis<tensor<16384x2x2x2xf32>, 3>, 2, 1>)
  %f19 = axis.factor %rep2 : !distributed.replication_axis<2> <2, 1>
  %lhs8 = axis.product (%f19 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %f20 = axis.factor %p0 : !distributed.physical_comm_axis<32, 1> <2, 16>
  %rhs8 = axis.product (%f20 : !axis.axis_factor<!distributed.physical_comm_axis<32, 1>, 2, 16>)
  %map = axis.map %lhs0, %lhs1, %lhs2, %lhs3, %lhs4, %lhs5, %lhs6, %lhs7, %lhs8 to %rhs0, %rhs1, %rhs2, %rhs3, %rhs4, %rhs5, %rhs6, %rhs7, %rhs8 : [!axis.factor_group<16384>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>] [!axis.factor_group<16384>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>]

  %in = tensor.empty() : tensor<16384xf32>
  %h = distributed.Collective %in : tensor<16384xf32> on %mesh_in : !axis.factor_group<32> to tensor<16384x2x2x2xf32> on %mesh_out : !axis.factor_group<32> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<16384x2x2x2xf32>> -> tensor<16384x2x2x2xf32>
}
