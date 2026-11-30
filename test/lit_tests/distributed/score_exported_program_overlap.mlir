// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// The overlap timeline: regions run on the device's stream in canonical
// order, and each collective runs in the background once its supplier
// finishes (lns::rollout). Every mesh here has 2 devices on one axis, compute
// at 1 FLOP/ns and memory fast enough (1000 bytes/ns) that a unary op on
// tensor<4096xf32> costs its 4096 flops in ns. The link moves 1 byte/ns with
// 1000 ns rounds and a 5000 ns launch, so an all-reduce of those 16384 bytes
// over 2 devices costs 22384 ns, the footprint
// distributed-print-primitive-footprints gives for kind=all-reduce
// payload-bytes=16384 extents=2 axes=0 bandwidths=1 latency=1000. The keys
// print sorted, and times are matched up to the rounding of their last digit.

// Without collectives the overlap is the serial sum: two regions of 4096 ns.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "headline": "overlap",
// CHECK:      "overlap": {
// CHECK-NEXT:   "communication_alone": 0,
// CHECK-NEXT:   "compute": {{8.192(0*[1-9]?)e-06}},
// CHECK-NEXT:   "exposed_communication": 0,
// CHECK-NEXT:   "idle": 0
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{8.192(0*[1-9]?)e-06}},
// CHECK-NEXT:   "serial": {{8.192(0*[1-9]?)e-06}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  return %a, %b : tensor<4096xf32>, tensor<4096xf32>
}

// -----

// An exposed collective: the region after it waits for all of it, so the
// overlap is the serial sum, 4096 + 22384 + 4096 = 30576 ns, with the whole
// all-reduce exposed.
// CHECK-LABEL: {{^[{]$}}
// CHECK:          "exposed_seconds": {{2.2384(0*[1-9]?)e-05}},
// CHECK:      "overlap": {
// CHECK-NEXT:   "communication_alone": {{2.2384(0*[1-9]?)e-05}},
// CHECK-NEXT:   "compute": {{8.192(0*[1-9]?)e-06}},
// CHECK-NEXT:   "exposed_communication": {{2.2384(0*[1-9]?)e-05}},
// CHECK-NEXT:   "idle": {{2.2384(0*[1-9]?)e-05}}
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{3.0576(0*[1-9]?)e-05}},
// CHECK-NEXT:   "serial": {{3.0576(0*[1-9]?)e-05}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %r : tensor<4096xf32>
  return %b : tensor<4096xf32>
}

// -----

// A collective hidden under independent work, which the canonical order finds
// though the exporter's order hides nothing: the program writes the
// independent chain (six ops, 24576 ns) after the region reading the
// all-reduce. That chain is at depth 0 and the reader at depth 1, so the
// chain runs first and the all-reduce (22384 ns) behind it. The overlap is
// 4096 + 24576 + 4096 = 32768 ns, against a serial sum of 55152 ns.
// CHECK-LABEL: {{^[{]$}}
// CHECK:          "exposed_seconds": 0,
// CHECK:      "overlap": {
// CHECK-NEXT:   "communication_alone": {{2.2384(0*[1-9]?)e-05}},
// CHECK-NEXT:   "compute": {{3.2768(0*[1-9]?)e-05}},
// CHECK-NEXT:   "exposed_communication": 0,
// CHECK-NEXT:   "idle": 0
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{3.2768(0*[1-9]?)e-05}},
// CHECK-NEXT:   "serial": {{5.5152(0*[1-9]?)e-05}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %r : tensor<4096xf32>
  %c0 = stablehlo.negate %y : tensor<4096xf32>
  %c1 = stablehlo.abs %c0 : tensor<4096xf32>
  %c2 = stablehlo.negate %c1 : tensor<4096xf32>
  %c3 = stablehlo.abs %c2 : tensor<4096xf32>
  %c4 = stablehlo.negate %c3 : tensor<4096xf32>
  %c5 = stablehlo.abs %c4 : tensor<4096xf32>
  return %b, %c5 : tensor<4096xf32>, tensor<4096xf32>
}

// -----

// A variadic all-reduce reads an all-gather still in flight and a region that
// ends early. It starts only once both have arrived: the all-gather of 65536
// bytes takes 6000 + 65536 = 71536 ns, the all-reduce of 131072 + 64 bytes
// 6000 + 131136 = 137136 ns after it, and the last region 16 ns, so the
// overlap is 208688 ns. Released after the early region alone, it would share
// the link with the all-gather and finish sooner.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{0.000208688(0*[1-9]?)}},
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<16384xf32>, %y: tensor<16xf32>) -> (tensor<32768xf32>, tensor<16xf32>) {
  %g = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<16384xf32>) -> tensor<32768xf32>
  %t = stablehlo.negate %y : tensor<16xf32>
  %r:2 = "stablehlo.all_reduce"(%g, %t) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<32768xf32>, tensor<16xf32>) -> (tensor<32768xf32>, tensor<16xf32>)
  %b = stablehlo.negate %r#1 : tensor<16xf32>
  return %r#0, %b : tensor<32768xf32>, tensor<16xf32>
}
