// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s

// rollout_kernel_priced_below_its_bytes: one kernel holds a free reshape and a
// negate of the same 4096-byte local input. The backend prices only the
// negate's 8192 bytes, 8192 ns at 1 B/ns of memory, while the kernel's
// boundary is 12288 bytes (its input and both results). The rollout clamps
// the kernel's memory use to what memory carries in its price, so the kernel
// alone takes 8192 ns rather than 12288 ns.
// The critical-path model also takes the kernel at its price.
// CHECK: remark: rollout time 8192 ns, sum of parts 8192 ns
// CHECK-NEXT: model time 8192 ns
// CHECK-NEXT: op 0: step 0 start 0 finish 8192 delay 0
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
      -> (tensor<2048xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
          tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) {
    %1 = stablehlo.reshape %arg1 : (tensor<2x1024xf32>) -> tensor<2048xf32>
    %2 = stablehlo.negate %arg1 : tensor<2x1024xf32>
    return %1, %2 : tensor<2048xf32>, tensor<2x1024xf32>
  }
}
