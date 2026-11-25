// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_latencies = [2.0e-6, 1.0e-6], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 walk=true" %s -o /dev/null 2>&1 | FileCheck %s

// walk_moves_past_local_slice: a matmul whose result is added to its own
// left operand, so the contracting axis (logical axis 1) is also the result's
// column axis. The all-reduce over mesh digit 0 is followed by a local slice
// on the same digit, which moves nothing and has no rounds. Physical axis 0
// has twice axis 1's round latency, so moving the group to digit 1 speeds the
// all-reduce and leaves the slice as it is: the walk takes and keeps it.
// CHECK: remark: walk start [0]
// CHECK-NEXT: path 0: [1]
// CHECK-NEXT: trial [1] rollout {{[0-9]+}} ns kept
// CHECK-NEXT: walk end [1]
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<64x64xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<64x64xf32>, tensor<64x64xf32>) -> tensor<64x64xf32>
    %1 = stablehlo.add %arg0, %0 : tensor<64x64xf32>
    return %1 : tensor<64x64xf32>
  }
}
