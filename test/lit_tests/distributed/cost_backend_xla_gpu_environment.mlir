// REQUIRES: cost-backend-xla-gpu
// RUN: env XLA_FLAGS="--xla_disable_hlo_passes=priority-fusion,fusion,multi_output_fusion --xla_gpu_autotune_level=4" enzymexlamlir-opt --distributed-annotate-kernel-latency %s | FileCheck %s

// XLA_FLAGS doesn't reach the xla_gpu backend: with fusion turned off by the
// flags, the chain would be priced as five kernels. It is priced as the one
// loop fusion of cost_backend_xla_gpu.mlir's @fused_elementwise_chain.
// CHECK-LABEL: func.func @flags_ignored
// CHECK: stablehlo.subtract {{.*}} {distributed.latency = 5.15{{[0-9]*}}e+03 : f64}
distributed.PhysicalMesh @mesh0 device_target "xla_gpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {gpu_spec = "a100_sxm_80"}}
func.func @flags_ignored(%x: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {
  %r = distributed.DistributedKernel (%x : tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<1024x1024xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<1024x1024xf32>):
    %0 = stablehlo.multiply %a, %a : tensor<1024x1024xf32>
    %1 = stablehlo.add %0, %a : tensor<1024x1024xf32>
    %2 = stablehlo.multiply %1, %1 : tensor<1024x1024xf32>
    %3 = stablehlo.exponential %2 : tensor<1024x1024xf32>
    %4 = stablehlo.subtract %3, %a : tensor<1024x1024xf32>
    distributed.DistributedYield (%4 : tensor<1024x1024xf32>)
  }
  return %r : tensor<1024x1024xf32>
}
