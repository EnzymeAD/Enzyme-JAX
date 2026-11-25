// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e11], axis_latencies = [2.0e-6], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0 unbound-events=true" %s -o /dev/null 2>&1 | FileCheck %s

// unbound_split_two_groups: a matmul whose contracting axis (logical axis 0)
// has two digits, one in each of two groups, on a mesh of one physical axis of
// extent 4. First-fit binds the groups to that axis's two mesh digits, and
// the all-reduce is one step over both: two rounds and 8 bytes, at 100 B/ns
// and 2000 ns per round. Each group gets half of each.
// CHECK: remark: unbound events binding [0 1] median link: bandwidth 100 B/ns round latency 2000 ns
// CHECK: event 1: all-reduce step 1 chain 0 latency 8000 ns volume [0:8] digits [0 1] after 0
// CHECK-NEXT: shares [0: 1 rounds 4 B 1: 1 rounds 4 B]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x", "y"}]>},
      %arg1: tensor<4x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", "y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x4xf32>, tensor<4x1xf32>) -> tensor<1x1xf32>
    return %0 : tensor<1x1xf32>
  }
}
