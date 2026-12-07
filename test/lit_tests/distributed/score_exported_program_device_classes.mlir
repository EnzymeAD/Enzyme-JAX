// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// A program that branches on the device through a stablehlo.case on a table
// read at partition_id, as a merged pipeline program does, is priced per
// device class: each class's program is the entry with its branches inlined,
// timed on its own stream, and a collective that several classes take part in
// starts once the last of them issues it. The meshes are those of
// score_exported_program_overlap.mlir: a unary op on tensor<4096xf32> costs
// 4096 ns, and an all-reduce of those 16384 bytes over 2 devices 22384 ns.

// Two submeshes of one device, joined by an all-reduce. Device 0 computes 3
// ops (12288 ns) before issuing it and 1 op after; device 1 issues it at once
// but waits for device 0, then computes 2 ops. Device 1 finishes last:
// 12288 + 22384 + 8192 = 42864 ns, against the 38768 ns of device 0, which
// pricing each class alone would take as the headline. Device 0 holds the
// most, 65536 bytes where it reads the all-reduce's result: %x, the
// all-reduce's operand %n2 (held at the all-reduce's own point), its result
// and %g; %n0 is a fused view of %x (FusionViews.h). Device 1 holds 49152
// (%x, the result and %f, the exponential %e being fused into the add).
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "classes": [
// CHECK-NEXT:   {
// CHECK-NEXT:     "devices": [
// CHECK-NEXT:       0
// CHECK-NEXT:     ],
// CHECK-NEXT:     "overlap": {{3.8768(0*[1-9]?)e-05}},
// CHECK-NEXT:     "peak": 65536,
// CHECK-NEXT:     "serial": {{3.8768(0*[1-9]?)e-05}},
// CHECK-NEXT:     "waiting": 0
// CHECK-NEXT:   },
// CHECK-NEXT:   {
// CHECK-NEXT:     "devices": [
// CHECK-NEXT:       1
// CHECK-NEXT:     ],
// CHECK-NEXT:     "overlap": {{4.2864(0*[1-9]?)e-05}},
// CHECK-NEXT:     "peak": 49152,
// CHECK-NEXT:     "serial": {{3.0576(0*[1-9]?)e-05}},
// CHECK-NEXT:     "waiting": {{1.2288(0*[1-9]?)e-05}}
// CHECK-NEXT:   }
// CHECK-NEXT: ],
// CHECK:      "memory": {
// CHECK:        "peak": 65536,
// CHECK:      "program": {
// CHECK:        "device_classes": 2,
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{4.2864(0*[1-9]?)e-05}},
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %a:2 = "stablehlo.case"(%i) ({
    %n0 = stablehlo.negate %x : tensor<4096xf32>
    %n1 = stablehlo.abs %n0 : tensor<4096xf32>
    %n2 = stablehlo.negate %n1 : tensor<4096xf32>
    stablehlo.return %n2, %n0 : tensor<4096xf32>, tensor<4096xf32>
  }, {
    stablehlo.return %x, %x : tensor<4096xf32>, tensor<4096xf32>
  }) : (tensor<i32>) -> (tensor<4096xf32>, tensor<4096xf32>)
  %r = "stablehlo.all_reduce"(%a#0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = "stablehlo.case"(%i) ({
    %g = stablehlo.add %r, %a#1 : tensor<4096xf32>
    stablehlo.return %g : tensor<4096xf32>
  }, {
    %e = stablehlo.exponential %r : tensor<4096xf32>
    %f = stablehlo.add %e, %a#1 : tensor<4096xf32>
    stablehlo.return %f : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %b : tensor<4096xf32>
}

// -----

// A class that takes no part in a collective neither waits for it nor runs
// it: devices 2 and 3 form one class, outside the permute from device 0 to
// device 1, and finish their own 2 ops (8192 ns) without waiting.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "classes": [
// CHECK:          {{^ +}}2,
// CHECK-NEXT:       3
// CHECK-NEXT:     ],
// CHECK-NEXT:     "overlap": {{8.192(0*[1-9]?)e-06}},
// CHECK-NEXT:     "peak": {{[0-9]+}},
// CHECK-NEXT:     "serial": {{8.192(0*[1-9]?)e-06}},
// CHECK-NEXT:     "waiting": 0
// CHECK-NEXT:   }
// CHECK-NEXT: ],
// CHECK:        "device_classes": 3,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %table = stablehlo.constant dense<[[0], [1], [2], [2]]> : tensor<4x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<4x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %a = "stablehlo.case"(%i) ({
    %n0 = stablehlo.negate %x : tensor<4096xf32>
    stablehlo.return %n0 : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }, {
    %m0 = stablehlo.negate %x : tensor<4096xf32>
    %m1 = stablehlo.abs %m0 : tensor<4096xf32>
    stablehlo.return %m1 : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %s = "stablehlo.collective_permute"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = "stablehlo.case"(%i) ({
    stablehlo.return %s : tensor<4096xf32>
  }, {
    %e = stablehlo.exponential %s : tensor<4096xf32>
    stablehlo.return %e : tensor<4096xf32>
  }, {
    stablehlo.return %a : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %b : tensor<4096xf32>
}

// -----

// A chain of shared all-reduces, each read by both classes before the next is
// issued. Device 1 computes 3 ops (12288 ns) before the first, so both
// classes start each all-reduce at device 1's issue: 12288, then
// 12288 + 22384 + 4096 = 38768, then 65248. Both finish at
// 65248 + 22384 + 4096 = 91728 ns, device 0 waiting 12288 ns: each wait
// ends at device 1's issue, however late device 0 issues within the chain.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "classes": [
// CHECK-NEXT:   {
// CHECK-NEXT:     "devices": [
// CHECK-NEXT:       0
// CHECK-NEXT:     ],
// CHECK-NEXT:     "overlap": {{9.1728(0*[1-9]?)e-05}},
// CHECK:          "waiting": {{1.2288(0*[1-9]?)e-05}}
// CHECK:          "devices": [
// CHECK-NEXT:       1
// CHECK-NEXT:     ],
// CHECK-NEXT:     "overlap": {{9.1728(0*[1-9]?)e-05}},
// CHECK:          "waiting": 0
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{9.1728(0*[1-9]?)e-05}},
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  %a = "stablehlo.case"(%i) ({
    stablehlo.return %x : tensor<4096xf32>
  }, {
    %n0 = stablehlo.negate %x : tensor<4096xf32>
    %n1 = stablehlo.abs %n0 : tensor<4096xf32>
    %n2 = stablehlo.negate %n1 : tensor<4096xf32>
    stablehlo.return %n2 : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  %r1 = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %r1 : tensor<4096xf32>
  %r2 = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.abs %r2 : tensor<4096xf32>
  %r3 = "stablehlo.all_reduce"(%c) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %d = stablehlo.negate %r3 : tensor<4096xf32>
  return %d : tensor<4096xf32>
}
