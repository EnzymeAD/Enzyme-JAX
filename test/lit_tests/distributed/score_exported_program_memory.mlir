// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// Peak memory per device. The points are the regions in canonical order;
// arguments are held at every point, a region's outputs from their region to
// their last reader, and a collective's output, a new buffer, from the point
// it is issued at to its last reader. Keys print sorted, and bytes are per
// device.

// Three regions: r0 (negate x, feeding an all-reduce), r1 (negate y, feeding
// a reduce-scatter), and r2 reading both results. Bytes held at each point,
// over 512 bytes of arguments:
//   r0: negate's 256 and the all-reduce's copy, issued here (256): 1024
//   r1: the all-reduce's copy, which r2 reads (256), negate's 256 and the
//       reduce-scatter's 128: 1152
//   r2: the all-reduce's copy, the reduce-scatter's 128 and the result's
//       128: 1024
// The peak is at r1 only because the all-reduce's copy is held from its
// issue. No result has an argument's type, so nothing is donated, and the
// 600-byte capacity doesn't hold the peak.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 512,
// CHECK-NEXT:   "capacity": 600,
// CHECK-NEXT:   "donated_arguments": 0,
// CHECK-NEXT:   "fits": false,
// CHECK-NEXT:   "fits_donated": false,
// CHECK-NEXT:   "peak": 1152,
// CHECK-NEXT:   "peak_donated": 1152,
// CHECK-NEXT:   "peak_region": 1,
// CHECK-NEXT:   "results": 128
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 600 : i64}

func.func @main(%x: tensor<64xf32>, %y: tensor<64xf32>) -> tensor<32xf32> {
  %a = stablehlo.negate %x : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %c = stablehlo.negate %y : tensor<64xf32>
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

func.func @main(%w: tensor<64xf32>) -> tensor<64xf32> {
  %u = stablehlo.negate %w : tensor<64xf32>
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

func.func @main(%w: tensor<64xf32>) -> tensor<64xf32> {
  %u = stablehlo.negate %w : tensor<64xf32>
  return %u : tensor<64xf32>
}

// -----

// Donation over two regions: r0 negates the 256-byte argument, which the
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

func.func @main(%w: tensor<64xf32>, %x: tensor<8xf32>) -> (tensor<64xf32>, tensor<32x8xf32>) {
  %u = stablehlo.negate %w : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %b = stablehlo.broadcast_in_dim %r, dims = [1] : (tensor<8xf32>) -> tensor<32x8xf32>
  return %u, %b : tensor<64xf32>, tensor<32x8xf32>
}

// -----

// Each result is paired with the first unmatched argument of its type, so a
// scalar loss returned first doesn't keep the parameters from being paired:
// the loss takes the scalar step argument, the update takes the 256-byte
// parameter, and the step's own update finds no argument left.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK-NEXT:   "arguments": 260,
// CHECK-NEXT:   "capacity": null,
// CHECK-NEXT:   "donated_arguments": 260,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%w: tensor<64xf32>, %step: tensor<f32>) -> (tensor<f32>, tensor<64xf32>, tensor<f32>) {
  %u = stablehlo.negate %w : tensor<64xf32>
  %loss = stablehlo.negate %step : tensor<f32>
  %next = stablehlo.abs %step : tensor<f32>
  return %loss, %u, %next : tensor<f32>, tensor<64xf32>, tensor<f32>
}
