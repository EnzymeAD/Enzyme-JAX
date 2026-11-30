// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="refine-rounds=0" %s -o %t.per_op
// RUN: enzymexlamlir-opt --distributed-schedule-exported-program="refine-rounds=1 report=%t.json" %s -o %t.refined
// RUN: diff %t.per_op %t.refined
// RUN: FileCheck %s --input-file=%t.json

// On a cpu mesh the cost backend is the per-op roofline, so a region's price
// is the sum of its ops' per-op prices and spreading it back over them gives
// each op its per-op price again, up to rounding: the refinement round
// writes back the order the first round did. The report holds both rounds.

// CHECK:      "rounds": [
// CHECK-NEXT:   {
// CHECK:        },
// CHECK-NEXT:   {
// CHECK:        }
// CHECK-NEXT: ],
// CHECK:      "refine_1":

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.exponential %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.add %r, %r : tensor<4096xf32>
  %c = stablehlo.exponential %y : tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%c) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %d = stablehlo.add %q, %q : tensor<4096xf32>
  %e = stablehlo.add %b, %d : tensor<4096xf32>
  return %e : tensor<4096xf32>
}
