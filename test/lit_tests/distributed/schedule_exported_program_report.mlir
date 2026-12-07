// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 1073741824}"' --distributed-schedule-exported-program=report=%t.fits %s | FileCheck %s --check-prefix=ORDER
// RUN: FileCheck %s --check-prefix=FITS --input-file=%t.fits
// RUN: FileCheck %s --check-prefix=ROUND --input-file=%t.fits
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 1024}"' --distributed-schedule-exported-program=report=%t.over %s -o /dev/null
// RUN: FileCheck %s --check-prefix=OVER --input-file=%t.over
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 1024}"' --distributed-schedule-exported-program="depth-memory-reduction=true report=%t.depth" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=OVER --input-file=%t.depth
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}"' --distributed-schedule-exported-program=report=%t.none %s -o /dev/null
// RUN: FileCheck %s --check-prefix=NONE --input-file=%t.none
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}"' --distributed-schedule-exported-program=report=%t.missing/report.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNWRITABLE

// The report of schedule=latency-hiding, and the memory limit the scheduler
// runs under, on one program whose all-reduce the scheduler issues earlier.

// The scheduler issues the all-reduce ahead of the exponential, the round
// keeps the schedule, and the report counts the all-reduce as moved.
// ORDER:      stablehlo.negate
// ORDER-NEXT: "stablehlo.all_reduce"
// ORDER:      stablehlo.exponential
// FITS: "moved_collectives": {{[1-9]}}

// Each round prices the order it started from and the schedule with the
// scorer's timeline, and keeps the schedule when it is no slower.
// ROUND:      "kept": "schedule",
// ROUND-NEXT: "latency_input": {{[0-9]}}
// ROUND-NEXT: "latency_schedule": {{[0-9]}}
// ROUND:      "reason": "time"

// A program within the device's capacity is scheduled against the capacity
// less the entry's parameters and result, which the scheduler's memory peak
// leaves out. The result counts once with %x, which is donated to it
// (2 x 16 KiB).
// FITS: "memory_input_output": 32768,
// FITS: "memory_limit": 1073709056,
// FITS: "memory_limit_exceeded": false,
// FITS: "memory_limit_source": "capacity"

// A program already over capacity in its given order is scheduled against
// its own peak there, so that the limit doesn't hold it back from the start.
// Reducing memory pressure by depth (off by default) is held to the same limit.
// OVER: "memory_limit": [[PEAK:[0-9]+]],
// OVER: "memory_limit_exceeded": false,
// OVER: "memory_limit_source": "as-given peak",
// OVER: "memory_peak_before": [[PEAK]]

// Without a capacity there is no limit.
// NONE: "memory_limit": null,
// NONE: "memory_limit_exceeded": false,
// NONE: "memory_limit_source": "none"

// A report that can't be written fails the pass.
// UNWRITABLE: error: can't write the report to {{.*}}.missing/report.json

func.func @main(%x: tensor<4096xf32> {tf.aliasing_output = 0 : i32}, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}
