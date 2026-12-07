// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// Peak memory per device. The points are the regions in program order;
// arguments are held at every point, a region's outputs from their region to
// their last reader, and a collective's output, a new buffer, from the first
// region after the collective to its last reader. A region's own buffers
// (score_exported_program_region_buffers.mlir) add at its point. Keys print
// sorted, and bytes are per device.

// Four regions, each first receive starting one: r0 (reverse x, feeding an
// all-reduce), r1 (reverse y, feeding a reduce-scatter), r2 (the slice
// receiving the all-reduce) and r3 (the add receiving the reduce-scatter).
// Bytes held at each point, over 512 bytes of arguments:
//   r0: the first reverse's 256: 768
//   r1: the first reverse's 256, read by the all-reduce in flight here, the
//       all-reduce's copy (256) and the second reverse's 256: 1280
//   r2: the all-reduce's copy, the second reverse's 256 (read by the
//       reduce-scatter in flight here), the reduce-scatter's 128 and the
//       slice's 128: 1280
//   r3: the reduce-scatter's 128, the slice's 128 and the result's 128: 896
// No argument is donated (tf.aliasing_output), and the 600-byte
// capacity doesn't hold the peak.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 512,
// CHECK-NEXT:   "capacity": 600,
// CHECK-NEXT:   "donated_arguments": 0,
// CHECK-NEXT:   "fits": false,
// CHECK-NEXT:   "fits_donated": false,
// CHECK-NEXT:   "peak": 1280,
// CHECK-NEXT:   "peak_donated": 1280,
// CHECK-NEXT:   "peak_region": 1,
// CHECK-NEXT:   "results": 128
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 600 : i64}

func.func @main(%x: tensor<64xf32>, %y: tensor<64xf32>) -> tensor<32xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %c = stablehlo.reverse %y, dims = [0] : tensor<64xf32>
  %q = "stablehlo.reduce_scatter"(%c) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, scatter_dimension = 0 : i64, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<32xf32>
  %h = stablehlo.slice %r [0:32] : (tensor<64xf32>) -> tensor<32xf32>
  %b = stablehlo.add %h, %q : tensor<32xf32>
  return %b : tensor<32xf32>
}

// -----

// A weight slice is held from where the program slices it, late in the
// program, beside its reader. Regions: r0 (reverse x), r1 (the slice
// receiving the first all-reduce), r2 (the weight slice w1 and its reshape t)
// and r3 (receiving the second all-reduce). The reshapes and the broadcast are
// fused views (FusionViews.h), so r3's slice h reads w1 itself. Over 12288
// bytes of arguments:
//   r0: the reverse's 4096: 16384
//   r1: the reverse's 4096, the all-reduce's copy (4096) and the slice's 64:
//       20544
//   r2: the slice's 64, the second all-reduce's copy (64) and w1's 4096:
//       16512
//   r3: the copy's 64, w1's 4096, the result's 2048 and its buffer h (2048):
//       20544
// Holding the weight slice from the start would put 24640 at r1.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 20544,
// CHECK-NEXT:   "peak_donated": 20544,
// CHECK-NEXT:   "peak_region": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<1024xf32>, %w: tensor<2x1024xf32>) -> tensor<512xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<1024xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<1024xf32>) -> tensor<1024xf32>
  %b = stablehlo.slice %r [0:16] : (tensor<1024xf32>) -> tensor<16xf32>
  %q = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<16xf32>) -> tensor<16xf32>
  %w1 = stablehlo.slice %w [1:2, 0:1024] : (tensor<2x1024xf32>) -> tensor<1x1024xf32>
  %t = stablehlo.reshape %w1 : (tensor<1x1024xf32>) -> tensor<1024xf32>
  %u = stablehlo.broadcast_in_dim %q, dims = [0] : (tensor<16xf32>) -> tensor<16x32xf32>
  %v = stablehlo.reshape %u : (tensor<16x32xf32>) -> tensor<512xf32>
  %h = stablehlo.slice %t [0:512] : (tensor<1024xf32>) -> tensor<512xf32>
  %c = stablehlo.add %v, %h : tensor<512xf32>
  return %c : tensor<512xf32>
}

// -----

// A collective reads its operand until the region before its first receive.
// The first all-reduce is in flight over r1 and r2, so its operand is held
// through r2. Regions: r0 (reverse x), r1 (reverse y), r2 (its reverse), r3
// (the add receiving the first all-reduce) and r4 (the add receiving the
// second).
// Over 512 bytes of arguments, at r2: the first reverse's 256, the first
// all-reduce's copy (256), the second (256, read by the second all-reduce in
// flight to r3), the second all-reduce's copy (256) and the third reverse's
// 256: 1792. Holding the operands only to the first region after each
// collective would give 1536.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1792,
// CHECK-NEXT:   "peak_donated": 1792,
// CHECK-NEXT:   "peak_region": 2,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %y: tensor<64xf32>) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %c1 = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %b = stablehlo.reverse %y, dims = [0] : tensor<64xf32>
  %c2 = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %d = stablehlo.reverse %b, dims = [0] : tensor<64xf32>
  %e = stablehlo.add %c1, %d : tensor<64xf32>
  %f = stablehlo.add %e, %c2 : tensor<64xf32>
  return %f : tensor<64xf32>
}

// -----

// A collective that another collective first reads is received there. The
// second all-reduce receives the first, and the slice in r1 receives the
// second, so the reverse's 1024 bytes are held through r1 only. At r2 (the
// broadcast receiving the third all-reduce), over 1024 bytes of arguments:
// the slice's 256, the third all-reduce's copy (256) and the broadcast's
// 4096: 5632. Holding the reverse to the last region would add its 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 5632,
// CHECK-NEXT:   "peak_donated": 5632,
// CHECK-NEXT:   "peak_region": 2,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<256xf32>) -> tensor<16x64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<256xf32>
  %c1 = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<256xf32>) -> tensor<256xf32>
  %c2 = "stablehlo.all_reduce"(%c1) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<256xf32>) -> tensor<256xf32>
  %b = stablehlo.slice %c2 [0:64] : (tensor<256xf32>) -> tensor<64xf32>
  %c3 = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %e = stablehlo.broadcast_in_dim %c3, dims = [1] : (tensor<64xf32>) -> tensor<16x64xf32>
  return %e : tensor<16x64xf32>
}

// -----

// A collective after the last region, a trailing all-reduce whose result the
// program returns, has no later point: its copy is counted at the last
// region, beside its operand. At r0 (the reverse): the argument's 256, the
// reverse's 256 and the copy's 256: 768.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 768,
// CHECK-NEXT:   "peak_donated": 512,
// CHECK-NEXT:   "peak_region": 0,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  return %r : tensor<64xf32>
}

// -----

// A step that returns its argument updated: with donation the result reuses
// the argument's buffer, so the peak is the 256-byte argument alone instead
// of the argument and the result (512). Only the donated peak fits in 300
// bytes.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 256,
// CHECK-NEXT:   "capacity": 300,
// CHECK-NEXT:   "donated_arguments": 256,
// CHECK-NEXT:   "fits": false,
// CHECK-NEXT:   "fits_donated": true,
// CHECK-NEXT:   "peak": 512,
// CHECK-NEXT:   "peak_donated": 256,
// CHECK-NEXT:   "peak_region": 0,
// CHECK-NEXT:   "results": 256
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 300 : i64}

func.func @main(%w: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %u = stablehlo.reverse %w, dims = [0] : tensor<64xf32>
  return %u : tensor<64xf32>
}

// -----

// Without a capacity the report can't say whether the program fits.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 256,
// CHECK-NEXT:   "capacity": null,
// CHECK-NEXT:   "donated_arguments": 256,
// CHECK-NEXT:   "fits": null,
// CHECK-NEXT:   "fits_donated": null,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%w: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %u = stablehlo.reverse %w, dims = [0] : tensor<64xf32>
  return %u : tensor<64xf32>
}

// -----

// Donation over two regions: r0 reverses the 256-byte argument, which the
// program returns updated, and r1 broadcasts an all-reduce of the other
// argument. The donated buffer is held at both points, as the argument and
// then as its update. At r1: the buffer (256), the second argument (32), the
// all-reduce's copy (32) and the broadcast (1024) make 1344. Without
// donation the update adds its own 256 at both points: 1600.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 288,
// CHECK-NEXT:   "capacity": 100000,
// CHECK-NEXT:   "donated_arguments": 256,
// CHECK-NEXT:   "fits": true,
// CHECK-NEXT:   "fits_donated": true,
// CHECK-NEXT:   "peak": 1600,
// CHECK-NEXT:   "peak_donated": 1344,
// CHECK-NEXT:   "peak_region": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 100000 : i64}

func.func @main(%w: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %x: tensor<8xf32>) -> (tensor<64xf32>, tensor<32x8xf32>) {
  %u = stablehlo.reverse %w, dims = [0] : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %b = stablehlo.broadcast_in_dim %r, dims = [1] : (tensor<8xf32>) -> tensor<32x8xf32>
  return %u, %b : tensor<64xf32>, tensor<32x8xf32>
}

// -----

// Only what the program declares (tf.aliasing_output) is donated, whatever
// the types: the 256-byte parameter, to its update returned second. The
// scalar step argument isn't donated, though two results have its type, so
// with donation the two scalar results still add 8 bytes to the 260 of
// arguments.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 260,
// CHECK-NEXT:   "capacity": null,
// CHECK-NEXT:   "donated_arguments": 256,
// CHECK:        "peak_donated": 268,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%w: tensor<64xf32> {tf.aliasing_output = 1 : i32}, %step: tensor<f32>) -> (tensor<f32>, tensor<64xf32>, tensor<f32>) {
  %u = stablehlo.reverse %w, dims = [0] : tensor<64xf32>
  %loss = stablehlo.negate %step : tensor<f32>
  %next = stablehlo.exponential %step : tensor<f32>
  return %loss, %u, %next : tensor<f32>, tensor<64xf32>, tensor<f32>
}

// -----

// A declared donation whose argument and result differ in type isn't counted:
// XLA can't alias the 512-byte result into the 256-byte argument's buffer.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 256,
// CHECK-NEXT:   "capacity": null,
// CHECK-NEXT:   "donated_arguments": 0,
// CHECK:        "peak": 768,
// CHECK-NEXT:   "peak_donated": 768,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%w: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<128xf32> {
  %c = stablehlo.concatenate %w, %w, dim = 0 : (tensor<64xf32>, tensor<64xf32>) -> tensor<128xf32>
  return %c : tensor<128xf32>
}

// -----

// An optimization barrier's result is the buffer of the value it passes
// through, so it adds nothing. Regions: r0 (reverse x into a), r1 (the
// barrier, b), r2 (receiving the first all-reduce) and r3 (receiving the
// second, reading b and a again). a is held from r0 to r3, b nowhere. At r3,
// over x's 256 bytes: a, the second all-reduce's operand (in flight there),
// its copy, the result and r3's buffer p, 256 each: 1536. Holding b too would
// give 1792.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1536,
// CHECK-NEXT:   "peak_donated": 1280,
// CHECK-NEXT:   "peak_region": 3,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %b = stablehlo.optimization_barrier %a : tensor<64xf32>
  %s = stablehlo.add %r, %b : tensor<64xf32>
  %q = "stablehlo.all_reduce"(%s) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %t = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %p = stablehlo.multiply %q, %b : tensor<64xf32>
  %y = stablehlo.add %p, %a : tensor<64xf32>
  return %y : tensor<64xf32>
}

// -----

// A barrier result returned in a donated argument's buffer makes the value it
// passes through donated: the 4096-byte permute result p, returned through the
// schedule-wait barrier b in x's buffer, adds nothing with donation: the
// donated peak is 5376 (with e, a 256-byte buffer of its region), and holding
// p there would make it 9472.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak_donated": 5376,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<1024xf32> {tf.aliasing_output = 0 : i32}, %y: tensor<64xf32> {tf.aliasing_output = 1 : i32}) -> (tensor<1024xf32>, tensor<64xf32>) {
  %p = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<1024xf32>) -> tensor<1024xf32>
  %b = stablehlo.optimization_barrier {distributed.schedule_wait} %p : tensor<1024xf32>
  %m = stablehlo.reverse %y, dims = [0] : tensor<64xf32>
  %q = "stablehlo.collective_permute"(%m) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<64xf32>) -> tensor<64xf32>
  %e = stablehlo.reverse %q, dims = [0] : tensor<64xf32>
  %e2 = stablehlo.reverse %e, dims = [0] : tensor<64xf32>
  %r = "stablehlo.collective_permute"(%e2) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<64xf32>) -> tensor<64xf32>
  %f = stablehlo.reverse %r, dims = [0] : tensor<64xf32>
  return %b, %f : tensor<1024xf32>, tensor<64xf32>
}
