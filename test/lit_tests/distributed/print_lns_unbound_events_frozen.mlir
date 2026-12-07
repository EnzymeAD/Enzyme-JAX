// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PERMUTE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO-GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=1,0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_ARRIVING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_WEIGHTED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_UNOWNED

// A plan's unbound events on a step whose groups' mesh digits sit on
// different physical axes, and on a step no group's mesh digit covers, then
// the owners of such steps once bound. The add's input is sharded x by y and
// its result y by x, so the edge between them is one permute over both axes of
// a 2x2 mesh. Each RUN line is one case, named by its check prefix.

// unbound_permute_groups_on_own_axes: logical axes 0 and 1 in one group each,
// bound first-fit to mesh digits 0 and 1, one per physical axis. The permute
// moves 64 bytes on each axis in one round per axis (4000 + 2 * 6000 ns at
// the median link). Each group gets the round and the bytes on its own axis,
// so each is charged on its own link.
// PERMUTE: remark: unbound events binding [0 1]
// PERMUTE: permute step {{[0-9]+}} chain 0 latency 16000 ns volume [0:64 1:64] digits [0 1]
// PERMUTE-NEXT: shares [0: 1 rounds 64 B 1: 1 rounds 64 B]

// unbound_step_on_no_group: logical axis 0 alone in a group, bound to mesh
// digit 0. The input's all-gather runs on mesh digit 1 only, so no group
// carries it and its shares are empty.
// NO-GROUP: remark: unbound events binding [0]
// NO-GROUP: all-gather step 0 chain 0 latency 10000 ns volume [1:64] digits [1] after input
// NO-GROUP-NEXT: shares []

// The owners of the same permutes once bound. Mesh digit 0's link carries
// 100 B/ns at 2000 ns a round, mesh digit 1's 50 B/ns at 10000 ns. Each group's
// share of a permute is one round and 64 B on its own link: 2000.64 ns on mesh
// digit 0, 10001.28 ns on mesh digit 1.

// owner_frozen_arrivals: axis 0 bound to mesh digit 1 and axis 1 to mesh digit
// 0, against the argument's x by y. The argument is frozen, so the input edge
// has no logical axes on its input side, and the axes arriving there own its
// permute, by share time: axis 0 10001.28 / 12001.92 = 0.83, axis 1 0.17. The
// add's two operands are the same argument, so their edges are identical and
// share one permute, as the lowering merges them.
// OWNER_ARRIVING: rollout time
// OWNER_ARRIVING: event 0: {{.*}} owners [0@0:0.83 1@1:0.17]{{$}}
// OWNER_ARRIVING-NOT: owners [0@0:0.83 1@1:0.17]
// OWNER_ARRIVING: rollout matches the sum of parts

// owner_weighted_by_share_time: the argument's own layout, so only the result's
// edge moves data: both axes leave their mesh digits for the result's y by x.
// The permute splits by share time, axis 0 on mesh digit 0 2000.64 / 12001.92
// = 0.17 and axis 1 0.83; so does `end`'s delay of 16001 ns.
// OWNER_WEIGHTED: rollout time
// OWNER_WEIGHTED: op 2: step 4 {{.*}} delays [0@0:2667 1@1:13334]{{$}}
// OWNER_WEIGHTED: event 1: {{.*}} owners [0@0:0.17 1@1:0.83]{{$}}

// owner_unowned_mesh_digit: axis 0 alone, on mesh digit 0. The inputs' shared
// all-gather runs on mesh digit 1, which no group is bound to, so its exposed
// time has no owner; the result edge's all-to-all is owned by axis 0, which
// leaves mesh digit 0.
// OWNER_UNOWNED: rollout time
// OWNER_UNOWNED: event 0: {{.*}} owners []{{$}}
// OWNER_UNOWNED: event 2: {{.*}} owners [0@0:1.00]{{$}}
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) {
    %0 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
