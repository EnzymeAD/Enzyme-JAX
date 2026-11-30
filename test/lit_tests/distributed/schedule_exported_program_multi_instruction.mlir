// RUN: enzymexlamlir-opt --distributed-schedule-exported-program %s | FileCheck %s

// An op the exporter writes as several instructions stands at, and is priced
// on, the instruction producing its result. A clamp with scalar bounds is two
// broadcasts and the clamp; the broadcasts don't read the all-reduce, but the
// clamp does, so it stays after the all-reduce and the independent
// exponential runs while the all-reduce is in flight.
// CHECK-LABEL: func.func @main
// CHECK:         %[[R:.*]] = "stablehlo.all_reduce"(%arg0)
// CHECK:         stablehlo.exponential %arg1
// CHECK-NEXT:    stablehlo.clamp %arg2, %[[R]], %arg3
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-4], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4096xf32>, %y: tensor<16xf32>, %low: tensor<f32>, %high: tensor<f32>) -> (tensor<4096xf32>, tensor<16xf32>) {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.clamp %low, %r, %high : (tensor<f32>, tensor<4096xf32>, tensor<f32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<16xf32>
  return %c, %b : tensor<4096xf32>, tensor<16xf32>
}
