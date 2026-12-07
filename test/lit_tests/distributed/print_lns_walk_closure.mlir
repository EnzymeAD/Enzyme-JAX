// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\", \"ring\"], axis_latencies = [0.0, 0.0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;1 binding=0,2 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>] {axis_latencies = [0.0, 0.0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;1 binding=0,2 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SWITCH
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {axis_topologies = [\"ring\"], axis_latencies = [0.0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;1 binding=0,2 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING8

// The binding walk's closure rule, on a matmul whose 4-extent contracting
// axis (logical axis 1) is split into two twin groups. On the 4x4 meshes,
// mesh digits 0 and 1 are physical axis 0's (strides 2 and 1), 2 and 3 axis
// 1's. Round latencies are 0, so every digit's lone-step link is the same,
// half the port: no move re-timed alone on its new digit's link is faster.
// Each RUN line is one case, named by its check prefix.

// walk_ring_closes_group: on two rings of 4, the groups start on the stride-2
// digits of different rings, so the all-reduce is a chain of two pair steps.
// Moving the first group to the second ring's free stride-1 digit puts both
// groups on one ring: one step over the whole ring, closed, at the full port
// and one launch. Only the closure rule passes that move; the walk rates it
// and keeps it.
// RING: remark: walk start [0,2] rollout {{[0-9]+}} ns
// RING-NEXT: path 0: [2,3] model {{[0-9]+}} ns
// RING-NEXT: trial [2,3] rollout {{[0-9]+}} ns kept
// RING-NEXT: walk end [2,3] rollout {{[0-9]+}} ns, 1 trials,

// walk_ring_of_8_regroups_within_axis: on one ring of 8, whose digits 0, 1
// and 2 have strides 4, 2 and 1, the groups start on digits 0 and 2, which
// are no contiguous run, so the all-reduce is two pair steps. Moving the
// first group to digit 1 keeps two digits on the ring but makes them one run
// of 4 at stride 1: a single step. Only the closure rule passes that move,
// as the ring's digit set changes though its size does not.
// RING8: remark: walk start [0,2] rollout {{[0-9]+}} ns
// RING8-NEXT: path 0: [1,2] model {{[0-9]+}} ns
// RING8-NEXT: trial [1,2] rollout {{[0-9]+}} ns kept

// negative_walk_switch_no_closure: the same plan on two switches. Moving a
// group beside the other would also merge the two steps, but the closure rule
// reads only ring and line axes, so no move passes the filter.
// SWITCH: remark: walk start [0,2] rollout [[TIME:[0-9]+]] ns
// SWITCH-NEXT: walk end [0,2] rollout [[TIME]] ns, 0 trials, 0 ratings
func.func @main(%a: tensor<256x4xf32>, %b: tensor<4x256xf32>) -> tensor<256x256xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<256x4xf32>, tensor<4x256xf32>) -> tensor<256x256xf32>
  return %0 : tensor<256x256xf32>
}
