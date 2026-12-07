// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\"], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;2 binding=0,1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s

// negative_walk_ring_swap_within_step: a matmul with two 2-extent contracting
// axes (logical axes 1 and 2), each a group, on the two digits of a ring of 4,
// so the all-reduce is one step over the whole ring. The one move swaps the
// groups between the ring's digits, which leaves that step as it is, so the
// filter does not re-time it and rejects the move: no rating, no trial.
// CHECK: remark: walk start [0,1] rollout [[TIME:[0-9]+]] ns
// CHECK-NEXT: walk end [0,1] rollout [[TIME]] ns, 0 trials, 0 ratings
func.func @main(%a: tensor<256x2x2xf32>, %b: tensor<2x2x256xf32>) -> tensor<256x256xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1, 2] x [0, 1] : (tensor<256x2x2xf32>, tensor<2x2x256xf32>) -> tensor<256x256xf32>
  return %0 : tensor<256x256xf32>
}
