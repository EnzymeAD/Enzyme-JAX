// RUN: (enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 part-keys=true" %s -o /dev/null 2>&1; enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=1 part-keys=true" %s -o /dev/null 2>&1) | FileCheck %s --check-prefix=KERNEL_DIGIT

// How the plan search's part cache keys each kernel's core, on two independent
// matmuls over a 2x2 mesh whose two physical axes have different links. The
// case is named by its check prefix.

// kernel_key_ignores_mesh_digit: the first dot's contracting axis 1, bound to
// mesh digit 0 and then to mesh digit 1. The dot is an ordinary kernel, whose
// price reads which of its digits share a mesh digit and their primes, not
// which mesh digit they are, so its key is the same at both bindings.
// KERNEL_DIGIT: remark: part keys
// KERNEL_DIGIT-NEXT: kernel 0: ordinary axes {{.*}} key {{\[}}[[KEY:[0-9 ]+]]{{\]}}
// KERNEL_DIGIT: remark: part keys
// KERNEL_DIGIT-NEXT: kernel 0: ordinary axes {{.*}} key {{\[}}[[KEY]]{{\]}}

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
