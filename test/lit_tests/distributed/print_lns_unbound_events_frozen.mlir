// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PERMUTE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NO-GROUP

// A plan's unbound events on a step whose groups' mesh digits sit on
// different physical axes, and on a step no group's mesh digit covers. The
// add's input is sharded x by y and its result y by x, so the edge between
// them is one permute over both axes of a 2x2 mesh. Each RUN line is one case,
// named by its check prefix.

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
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
      -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) {
    %0 = stablehlo.add %arg0, %arg0 : tensor<8x8xf32>
    return %0 : tensor<8x8xf32>
  }
}
