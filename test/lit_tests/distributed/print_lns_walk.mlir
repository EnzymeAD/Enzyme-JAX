// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SLOW
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;4 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SWAP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=4;1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REORDERED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FAST
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EMPTY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\"], axis_latencies = [0.0], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING-EQUAL
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = [\"ring\"], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING-HOPS

// The binding walk on plans of two independent matmuls on a 2x2 mesh whose
// physical axis 0 carries 1 B/ns and axis 1 100 B/ns, so mesh digit 0 is slow
// and mesh digit 1 fast; both have the default round latency. Memory is far
// above the links, so only link bandwidth separates bindings. Logical axis 1
// is the first dot's contracting axis, whose all-reduce moves 256 KiB; axis 4
// is the second's, moving 16 KiB. Each RUN line is one case, named by its
// check prefix. Times are checked only by their number of digits, which
// orders them: on the slow link the heavy all-reduce takes six digits of ns
// and the light one five; on the fast link the heavy one takes four.

// walk_avoids_slow_link: one group, the first dot's axis, which first-fit
// puts on the slow mesh digit 0. Its all-reduce feeds `end`, so it is on the
// model's critical path and moving it to digit 1 speeds it: the path is that
// one move, rolled out and kept, and the walk ends there.
// SLOW: remark: walk start [0] rollout {{[0-9]{6} ns}} model {{[0-9]{6} ns}}
// SLOW-NEXT: path 0: [1] model {{[0-9]{4} ns}}
// SLOW-NEXT: trial [1] rollout {{[0-9]{4} ns}} kept
// SLOW-NEXT: walk end [1] rollout {{[0-9]{4} ns}}, 1 trials,

// walk_swaps_groups: both dots' axes, first-fit putting the heavier
// all-reduce on the slow digit. The one move, the first group to digit 1,
// swaps the two groups; the light all-reduce on the slow link still beats the
// heavy one there.
// SWAP: remark: walk start [0,1] rollout {{[0-9]{6} ns}}
// SWAP-NEXT: path 0: [1,0] model {{[0-9]{5} ns}}
// SWAP-NEXT: trial [1,0] rollout {{[0-9]{5} ns}} kept
// SWAP-NEXT: walk end [1,0] rollout {{[0-9]{5} ns}}, 1 trials,

// walk_swaps_groups_reordered: the same plan with its groups listed the other
// way round. Bindings print in the order given, so the walk is the same one.
// REORDERED: remark: walk start [1,0] rollout {{[0-9]{6} ns}}
// REORDERED-NEXT: path 0: [0,1] model {{[0-9]{5} ns}}
// REORDERED-NEXT: trial [0,1] rollout {{[0-9]{5} ns}} kept
// REORDERED-NEXT: walk end [0,1] rollout {{[0-9]{5} ns}}, 1 trials,

// negative_walk_on_fast_link: the one group started on the fast digit. Its
// all-reduce would be slower on digit 0, so no move passes the filter: no
// path, no trial, no rating, and the walk ends at its start.
// FAST: remark: walk start [1] rollout [[TIME:[0-9]+]] ns
// FAST-NEXT: walk end [1] rollout [[TIME]] ns, 0 trials, 0 ratings

// walk_ring_equal_links_no_trial: the first dot's axis on a ring of 4 with
// no round latency, whose two digits are swap classes of their own and whose
// lone-step links are equal (half the port: a closed pair at stride 2, an
// open pair at stride 1). The one move, to the ring's other digit, would not
// speed the all-reduce, so the filter rejects it: no rating, no trial.
// RING-EQUAL: remark: walk start [0] rollout [[TIME:[0-9]+]] ns
// RING-EQUAL-NEXT: walk end [0] rollout [[TIME]] ns, 0 trials, 0 ratings

// walk_ring_one_hop: the same at the default round latency. The stride-2
// digit's pair steps cross two links and the stride-1 digit's one, so the
// stride-1 digit's lone-step link has half the round latency: the move passes
// the filter and is kept.
// RING-HOPS: remark: walk start [0] rollout {{[0-9]+}} ns
// RING-HOPS-NEXT: path 0: [1] model {{[0-9]+}} ns
// RING-HOPS-NEXT: trial [1] rollout {{[0-9]+}} ns kept
// RING-HOPS-NEXT: walk end [1] rollout {{[0-9]+}} ns, 1 trials,

// negative_walk_no_groups: without `plan`, the plan without groups, which is
// not walked.
// EMPTY: remark: walk start [] rollout [[TIME:[0-9]+]] ns
// EMPTY-NEXT: walk end [] rollout [[TIME]] ns, 0 trials, 0 ratings
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<256x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<64x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x2xf32>, tensor<2x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<64x2xf32>, tensor<2x64xf32>) -> tensor<64x64xf32>
    return %0, %1 : tensor<256x256xf32>, tensor<64x64xf32>
  }
}
