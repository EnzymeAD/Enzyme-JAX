// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program="reference-seconds=1.0e-4 heavy-share=0.001" %s -o /dev/null | FileCheck %s --check-prefix=HEAVY
// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program="reference-seconds=1.0e-4 heavy-share=0.0015" %s -o /dev/null | FileCheck %s --check-prefix=LIGHT
// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program=reference-only %s -o /dev/null | FileCheck %s --check-prefix=REFERENCE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-score-exported-program=report=%t.missing/report.json %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPORT

// distributed-score-exported-program prices a per-device program and prints
// its JSON report. Each mesh but the last two cases' has 2 devices on one
// axis, 1 FLOP/ns and 1 byte/ns of memory, and a 1 byte/ns link with 1000 ns
// rounds and a 5000 ns launch. A unary op on tensor<4xf32> costs 16 + 16 =
// 32 ns. An all-reduce of 16 bytes over 2 devices is planned at 6016 ns, the
// footprint distributed-print-primitive-footprints gives for kind=all-reduce
// payload-bytes=16 extents=2 axes=0 bandwidths=1 latency=1000. The timeline
// times it alone at 16 ns more: it also moves twice its 16 bytes through the
// 1 byte/ns memory, which outlasts its 16 ns on the link.
//
// The report's keys print sorted, so each case's checks follow key order
// from the `{` that opens its report. Times are seconds, matched up to the
// rounding of their last digit.

// A report path that can't be written is an error.
// REPORT: error: can't write the report to {{.*}}missing/report.json

// The serial sum: a region before the all-reduce and one after it, each 32 ns,
// and the all-reduce timed alone. Without a reference the heavy tier keeps
// its keys, all null but the share.
// CHECK-LABEL: {{^[{]$}}
// CHECK:        "heavy": {
// CHECK-NEXT:     "coverage": null,
// CHECK-NEXT:     "invocations": null,
// CHECK-NEXT:     "reference_seconds": null,
// CHECK-NEXT:     "regions": null,
// CHECK-NEXT:     "share": 0.001,
// CHECK-NEXT:     "threshold": null
// CHECK:      "collectives": [
// CHECK-NEXT:   {
// CHECK-NEXT:     "axes": [
// CHECK-NEXT:       0
// CHECK-NEXT:     ],
// CHECK-NEXT:     "bytes": 16,
// CHECK-NEXT:     "count": 1,
// CHECK:          "group_size": 2,
// CHECK-NEXT:     "irregular": false,
// CHECK-NEXT:     "kind": "all_reduce",
// CHECK-NEXT:     "serial_seconds": {{6.032(0*[1-9]?)e-06}}
// CHECK:      "program": {
// CHECK-NEXT:   "backend": "roofline",
// CHECK-NEXT:   "device_classes": 1,
// CHECK-NEXT:   "devices": 2,
// CHECK-NEXT:   "entry": "main",
// CHECK-NEXT:   "mesh": "mesh"
// CHECK:      "schema": "enzymexla.exported-score/1",
// CHECK-NEXT: "serial": {
// CHECK-NEXT:   "communication": {{6.032(0*[1-9]?)e-06}},
// CHECK-NEXT:   "compute": {{6.4(0*[1-9]?)e-08}}
// The overlap has nothing to hide the all-reduce under, so it is the serial
// sum.
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{6.096(0*[1-9]?)e-06}},
// CHECK-NEXT:   "serial": {{6.096(0*[1-9]?)e-06}}
// HEAVY-LABEL: {{^[{]$}}
// LIGHT-LABEL: {{^[{]$}}
// REFERENCE-LABEL: {{^[{]$}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %r : tensor<4xf32>
  return %b : tensor<4xf32>
}


// -----

// Calls are inlined. A callee called on each side of an all-reduce gives two
// regions of the same text, priced by one backend invocation. Our export's
// global @main is dropped: the per-device function is scored.
// CHECK-LABEL: {{^[{]$}}
// CHECK-NEXT: "backend": {
// CHECK-NEXT:   "cache_hits": 1,
// CHECK:        "invocations": 1,
// CHECK-NEXT:   "name": "roofline",
// CHECK-NEXT:   "regions": 2,
// CHECK-NEXT:   "unique_normalized": 1,
// CHECK-NEXT:   "unique_text": 1
// CHECK:        "entry": "main_per_device",
// CHECK:        "compute": {{1.28(0*[1-9]?)e-07}}
// CHECK:      "top": [
// CHECK-NEXT:   {
// CHECK-NEXT:     "classes": [
// CHECK-NEXT:       "elementwise"
// CHECK-NEXT:     ],
// CHECK:          "multiplicity": 2,
// CHECK-NEXT:     "ops": 2,
// CHECK-NEXT:     "region": 0,
// CHECK-NEXT:     "seconds": {{6.4(0*[1-9]?)e-08}},
// CHECK-NEXT:     "share": 1
//
// The heavy tier: the reference is 1e-4 s, so at a share of 0.001 the
// threshold is 100 ns. Each region costs 64 ns, below it alone, but the two
// share a price, and their 128 ns reach it: one heavy invocation covering all
// of the compute. At a share of 0.0015 (150 ns) nothing is big-ticket.
// HEAVY-LABEL: {{^[{]$}}
// HEAVY:      "heavy": {
// HEAVY-NEXT:   "coverage": 1,
// HEAVY-NEXT:   "invocations": 1,
// HEAVY-NEXT:   "reference_seconds": 0.0001,
// HEAVY-NEXT:   "regions": 2,
// HEAVY-NEXT:   "share": 0.001,
// HEAVY-NEXT:   "threshold": {{1(.0*[1-9]?)?e-07}}
// LIGHT-LABEL: {{^[{]$}}
// LIGHT:      "heavy": {
// LIGHT-NEXT:   "coverage": 0,
// LIGHT-NEXT:   "invocations": 0,
// LIGHT-NEXT:   "reference_seconds": 0.0001,
// LIGHT-NEXT:   "regions": 0,
//
// The reference: the roofline time of the inlined entry's compute ops over
// the 2 devices. The all-reduce is communication, not compute, so it is four
// unary ops of 32 ns: 128 / 2 = 64 ns per device.
// REFERENCE-LABEL: {{^[{]$}}
// REFERENCE-NEXT: "reference": {
// REFERENCE-NEXT:   "devices": 2,
// REFERENCE-NEXT:   "roofline_seconds": {{1.28(0*[1-9]?)e-07}},
// REFERENCE-NEXT:   "seconds": {{6.4(0*[1-9]?)e-08}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = call @main_per_device(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

func.func private @layer(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %b = stablehlo.exponential %a : tensor<4xf32>
  return %b : tensor<4xf32>
}

func.func private @main_per_device(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = call @layer(%x) : (tensor<4xf32>) -> tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = call @layer(%r) : (tensor<4xf32>) -> tensor<4xf32>
  return %b : tensor<4xf32>
}


// -----

// An op the roofline doesn't know is priced by its bytes and counted.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "unknown_ops": {
// CHECK-NEXT:   "stablehlo.count_leading_zeros": 1
// CHECK-NEXT: }
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xi32>) -> tensor<4xi32> {
  %a = stablehlo.count_leading_zeros %x : tensor<4xi32>
  return %a : tensor<4xi32>
}

// -----

// A public callee is inlined like a private one, and dropped once nothing
// calls it.
// CHECK-LABEL: {{^[{]$}}
// CHECK:        "regions": 1,
// CHECK:        "entry": "main",
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @layer(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  return %a : tensor<4xf32>
}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = call @layer(%x) : (tensor<4xf32>) -> tensor<4xf32>
  return %a : tensor<4xf32>
}

// -----

// An irregular group larger than any one axis: groups of 4 on a 2 x 2 x 2
// mesh that vary on every axis but are no product of digits. It is priced as
// one atom of 4 devices on its slowest axis, which has 2, and is timed with
// that whole axis as its digits.
// CHECK-LABEL: {{^[{]$}}
// CHECK:          "group_size": 4,
// CHECK-NEXT:     "irregular": true,
// CHECK-NEXT:     "kind": "all_reduce",
// CHECK:          "irregular_collectives": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 2.0e9, 3.0e9], axis_latencies = [1.0e-6, 1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 3, 5, 6], [1, 2, 4, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %r : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// A product of digits that don't start and end at prime-digit boundaries: on
// an axis of 12, cut at strides 1, 3 and 6, groups {0, 1, 6, 7} hold the digit
// of stride 1 and extent 2. The group is priced and timed as irregular, as
// the timeline places each step atom on whole prime digits.
// CHECK-LABEL: {{^[{]$}}
// CHECK:          "group_size": 4,
// CHECK-NEXT:     "irregular": true,
// CHECK-NEXT:     "kind": "all_reduce",
// CHECK:          "irregular_collectives": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<12, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11]]> : tensor<3x4xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %b = stablehlo.exponential %r : tensor<4xf32>
  return %b : tensor<4xf32>
}
