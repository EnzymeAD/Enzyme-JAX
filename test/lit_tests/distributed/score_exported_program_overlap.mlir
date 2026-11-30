// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// The overlap timeline: regions run on the device's stream in program order,
// and each collective runs in the background from where the program issues it,
// once its operands have arrived (lns::rollout). Every mesh here has 2 devices
// on one axis, compute at 1 FLOP/ns and memory fast enough (1000 bytes/ns) that
// a unary op on tensor<4096xf32> costs its 4096 flops in ns. The link moves 1
// byte/ns with 1000 ns rounds and a 5000 ns launch, so an all-reduce of those
// 16384 bytes over 2 devices costs 22384 ns, the footprint
// distributed-print-primitive-footprints gives for kind=all-reduce
// payload-bytes=16384 extents=2 axes=0 bandwidths=1 latency=1000. The keys
// print sorted, and times are matched up to the rounding of their last digit.

// Without collectives the overlap is the serial sum: one region of two ops,
// 4096 ns each.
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

// A collective hidden under the work the program writes between it and its
// first receive: the independent chain (six ops, 24576 ns) runs while the
// all-reduce (22384 ns) is in flight. The overlap is 4096 + 24576 + 4096 =
// 32768 ns, against a serial sum of 55152 ns.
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
  %c0 = stablehlo.negate %y : tensor<4096xf32>
  %c1 = stablehlo.abs %c0 : tensor<4096xf32>
  %c2 = stablehlo.negate %c1 : tensor<4096xf32>
  %c3 = stablehlo.abs %c2 : tensor<4096xf32>
  %c4 = stablehlo.negate %c3 : tensor<4096xf32>
  %c5 = stablehlo.abs %c4 : tensor<4096xf32>
  %b = stablehlo.exponential %r : tensor<4096xf32>
  return %b, %c5 : tensor<4096xf32>, tensor<4096xf32>
}

// -----

// The same chain written after the first receive is in the receiving region,
// which waits for the all-reduce, so all 22384 ns are exposed and the overlap
// is the serial sum.
// CHECK-LABEL: {{^[{]$}}
// CHECK:          "exposed_seconds": {{2.2384(0*[1-9]?)e-05}},
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{5.5152(0*[1-9]?)e-05}},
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

// A collective is issued where the program puts it, even if its operand is
// ready earlier. The second all-reduce reads the first region's abs but
// follows the chain, so it runs from the chain's end, 8192 + 24576 = 32768
// ns, to 55152 ns. The exponential receives the first all-reduce and runs at
// once (to 36864 ns); the add receives the second and waits for it, ending at
// 59248 ns with 55152 - 36864 = 18288 ns exposed.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "exposed_communication": {{1.8288(0*[1-9]?)e-05}},
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{5.9248(0*[1-9]?)e-05}},
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %a2 = stablehlo.abs %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c0 = stablehlo.negate %y : tensor<4096xf32>
  %c1 = stablehlo.abs %c0 : tensor<4096xf32>
  %c2 = stablehlo.negate %c1 : tensor<4096xf32>
  %c3 = stablehlo.abs %c2 : tensor<4096xf32>
  %c4 = stablehlo.negate %c3 : tensor<4096xf32>
  %c5 = stablehlo.abs %c4 : tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%a2) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %r : tensor<4096xf32>
  %d = stablehlo.add %b, %q : tensor<4096xf32>
  return %d, %c5 : tensor<4096xf32>, tensor<4096xf32>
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

// -----

// A collective that moves nothing (each device its own group) passes its
// operand's event to its readers. Its operand is an all-reduce issued after
// the negate (4096 ns) and landing at 4096 + 22384 = 26480 ns, so the
// exponential reading the no-op's result waits for it and ends at 30576 ns,
// with all 22384 ns exposed. Waiting only for the region the no-op is issued
// after, it would end at 8192 ns.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "exposed_communication": {{2.2384(0*[1-9]?)e-05}},
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": {{3.0576(0*[1-9]?)e-05}},
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %p = "stablehlo.all_reduce"(%r) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0], [1]]> : tensor<2x1xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %p : tensor<4096xf32>
  return %b : tensor<4096xf32>
}

// -----

// The serial time bounds the overlap even when the memory channel, as slow as
// the link here, slows the collective beyond its planned price: an exposed
// collective with nothing beside it to overlap gives overlap = serial.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "time": {
// CHECK-NEXT:   "overlap": [[TIME:[0-9.e-]+]],
// CHECK-NEXT:   "serial": [[TIME]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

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
