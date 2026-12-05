// RUN: rm -rf %t
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%t" %s -o /dev/null
// RUN: cat %t/*.mlir | FileCheck %s

// A barrier of the program's own (as jax.checkpoint writes) over a region's
// parameters stays in the region's module, unlike a schedule-wait barrier:
// without it, XLA would merge the recomputed tanh with the original.
// CHECK:      func.func @kernel(%[[R:[^:]*]]: tensor<4xf32>)
// CHECK:        stablehlo.tanh %[[R]]
// CHECK:        %[[B:.*]] = stablehlo.optimization_barrier {{.*}}%[[R]] :
// CHECK:        stablehlo.tanh %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %t = stablehlo.tanh %r : tensor<4xf32>
  %b = stablehlo.optimization_barrier %r : tensor<4xf32>
  %u = stablehlo.tanh %b : tensor<4xf32>
  %y = stablehlo.multiply %t, %u : tensor<4xf32>
  return %y : tensor<4xf32>
}
