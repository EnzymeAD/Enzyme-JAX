// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// A region's own buffers in the scorer's peak memory: a value a region makes
// and reads itself is held from its op through its last reader in the region,
// and the region's point adds the most such values hold at one op. Every
// 64-element f32 tensor is 256 bytes. The ops making buffers are reverses, as
// elementwise ops whose fusing extends inputs smaller than their results are
// fused views, which hold none (score_exported_program_memory_views.mlir).

// A chain of reverses a = rev(x), b = rev(a), c = rev(b) in one region, c
// returned. a and b are both live at b's reverse: buffers 512. Held: x 256 +
// c 256 + 512.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1024,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %b = stablehlo.reverse %a, dims = [0] : tensor<64xf32>
  %c = stablehlo.reverse %b, dims = [0] : tensor<64xf32>
  return %c : tensor<64xf32>
}

// -----

// A large intermediate inside one region: a = rev(x) and b = rev(a) are
// concatenated into a
// 512-byte cat, whose middle half s is added to x. At the concatenation a, b
// and cat are live: buffers 1024. Held: x 256 + the sum 256 + 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1536,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %b = stablehlo.reverse %a, dims = [0] : tensor<64xf32>
  %cat = stablehlo.concatenate %a, %b, dim = 0 : (tensor<64xf32>, tensor<64xf32>) -> tensor<128xf32>
  %s = stablehlo.slice %cat [32:96] : (tensor<128xf32>) -> tensor<64xf32>
  %r = stablehlo.add %s, %x : tensor<64xf32>
  return %r : tensor<64xf32>
}

// -----

// A value crossing regions keeps its own rule. r0 reverses x into a, which an
// all-reduce reads, so a is r0's output and no buffer. r1 receives the
// all-reduce and takes b = rev(r) and c = rev(b); b is r1's buffer.
//  - r0: x 256 + a 256 = 512;
//  - r1: x 256 + a 256 (the all-reduce's operand, held at its point) + the
//    all-reduce's copy 256 + c 256 + buffer b 256 = 1280.
// With donation c shares x's buffer: 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1280,
// CHECK-NEXT:   "peak_donated": 1024,
// CHECK-NEXT:   "peak_region": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<64xf32>) -> tensor<64xf32>
  %b = stablehlo.reverse %r, dims = [0] : tensor<64xf32>
  %c = stablehlo.reverse %b, dims = [0] : tensor<64xf32>
  return %c : tensor<64xf32>
}

// -----

// An optimization barrier's result is the buffer of the value it passes
// through. a is held from its reverse through the reverse reading
// the barrier's result, and the barrier adds nothing: buffers a + e = 512 at
// e's reverse. Held: x 256 + the sum 256 + 512.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1024,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %b = stablehlo.optimization_barrier %a : tensor<64xf32>
  %e = stablehlo.reverse %b, dims = [0] : tensor<64xf32>
  %r = stablehlo.add %e, %x : tensor<64xf32>
  return %r : tensor<64xf32>
}

// -----

// Negative: a value that leaves the region through a barrier is the region's
// output, not a buffer. a reaches the return only through the barrier b, so
// it is held once, as b. Held: x 256 + b 256.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 512,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%x: tensor<64xf32> {tf.aliasing_output = 0 : i32}) -> tensor<64xf32> {
  %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
  %b = stablehlo.optimization_barrier %a : tensor<64xf32>
  return %b : tensor<64xf32>
}
