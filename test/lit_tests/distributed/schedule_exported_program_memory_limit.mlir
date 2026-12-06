// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 1024}"' --distributed-schedule-exported-program="refine-rounds=1 report=%t.over" %s | FileCheck %s --check-prefix=OVER
// RUN: FileCheck %s --check-prefix=OVER-REPORT --input-file=%t.over
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 1073741824}"' --distributed-schedule-exported-program=report=%t.fits %s | FileCheck %s --check-prefix=FITS
// RUN: FileCheck %s --check-prefix=FITS-REPORT --input-file=%t.fits

// A schedule whose memory peak exceeds the limit is dropped for the order the
// round started from. To hide the all-reduce, the scheduler moves the
// exponential of %x and its dot after it, so the 64 KiB %a is live alongside
// the all-reduce's operand and result.

// Over capacity in its given order, the program is scheduled against its own
// peak there. Both rounds exceed it and keep the program's order without
// pricing the schedule.
// OVER:      %[[A:.*]] = stablehlo.exponential %arg0
// OVER-NEXT: stablehlo.dot_general %[[A]], %[[A]]
// OVER-NEXT: stablehlo.exponential %arg1
// OVER:      "stablehlo.all_reduce"
// OVER-REPORT:      "moved_collectives": 0,
// OVER-REPORT:      "kept": "input",
// OVER-REPORT-NEXT: "latency_input": {{[0-9]}}
// OVER-REPORT-NEXT: "latency_schedule": null,
// OVER-REPORT:      "memory_limit_exceeded": true,
// OVER-REPORT:      "reason": "memory"
// OVER-REPORT:      "kept": "input",
// OVER-REPORT-NEXT: "latency_input": {{[0-9]}}
// OVER-REPORT-NEXT: "latency_schedule": null,
// OVER-REPORT:      "memory_limit_exceeded": true,
// OVER-REPORT:      "reason": "memory"

// With room for the schedule's peak, the scheduler's order is kept.
// FITS:      "stablehlo.all_reduce"
// FITS:      %[[A:.*]] = stablehlo.exponential %arg0
// FITS-NEXT: stablehlo.dot_general %[[A]], %[[A]]
// FITS-REPORT:      "kept": "schedule",
// FITS-REPORT:      "memory_limit_exceeded": false,

func.func @main(%x: tensor<16384xf32>, %z: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<f32>) {
  %a = stablehlo.exponential %x : tensor<16384xf32>
  %dw = stablehlo.dot_general %a, %a, contracting_dims = [0] x [0] : (tensor<16384xf32>, tensor<16384xf32>) -> tensor<f32>
  %t1 = stablehlo.exponential %z : tensor<4096xf32>
  %t2 = stablehlo.exponential %t1 : tensor<4096xf32>
  %w = stablehlo.add %t1, %t2 : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%w) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r, %dw : tensor<4096xf32>, tensor<f32>
}
