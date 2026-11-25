// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s

// rollout_free_kernel_takes_no_time: the backend prices the reshape at 0 ns
// though it reads and writes 8192 bytes. Memory carries 1 B/ns here, so were
// those bytes charged to memory the reshape would take 8192 ns; the rollout
// keeps a kernel alone at its price, and the time is the sum of parts, 0 ns.
// The critical-path model also takes the reshape at its price.
// CHECK: remark: rollout time 0 ns, sum of parts 0 ns
// CHECK-NEXT: model time 0 ns
// CHECK-NEXT: op 0: step 0 start 0 finish 0 delay 0
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
      -> (tensor<2048xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
    %1 = stablehlo.reshape %arg1 : (tensor<2x1024xf32>) -> tensor<2048xf32>
    return %1 : tensor<2048xf32>
  }
}
