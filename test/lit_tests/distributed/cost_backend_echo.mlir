// REQUIRES: cost-backend-echo
// RUN: enzymexlamlir-opt --distributed-annotate-kernel-latency %s | FileCheck %s

// A mesh naming an optional backend linked in by its build flag is priced by
// it: the test backend "echo" gives every op 1 ns, even the reshape the
// roofline prices at 0.
// CHECK-LABEL: func.func @echo_latency
// CHECK: stablehlo.add {{.*}} {distributed.latency = 1.000000e+00 : f64}
// CHECK: stablehlo.reshape {{.*}} {distributed.latency = 1.000000e+00 : f64}
distributed.PhysicalMesh @mesh0 device_target "echo" axes [!distributed.physical_comm_axis<2, 1>]
func.func @echo_latency(%x: tensor<4xf32>) -> tensor<2x2xf32> {
  %r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<4xf32>):
    %s = stablehlo.add %a, %a : tensor<4xf32>
    %t = stablehlo.reshape %s : (tensor<4xf32>) -> tensor<2x2xf32>
    distributed.DistributedYield (%t : tensor<2x2xf32>)
  }
  return %r : tensor<2x2xf32>
}
