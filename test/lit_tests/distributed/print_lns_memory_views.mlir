// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// Fused views in the plan search's memory account (FusionViews.h): unary
// elementwise ops, broadcasts, reshapes and transposes that every reader fuses
// hold no buffer of their own; their readers read their input. Nothing is
// sharded (plan none), so each tensor is whole.

// Kernel results that are views of their kernels' operands pass those
// operands' tensors on. Step 0 squares s into m (8 f32, 32 bytes); steps 1
// and 3 broadcast t and m to 8x16 (512 bytes each), and edges carry both to
// the adds of step 5, which fuse them. The broadcasts hold nothing, and m is
// held until step 5. The first sum is a fused view too, as both its inputs
// are step 5's operands. Main's arguments are s 32, t 32 and w 512, and the
// result (512 bytes), which main returns, is held at every point.
//  - steps 0 to 5: s + t + w + m + the result = 1120.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1120 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1120 copies []{{$}}
// CHECK-NEXT: point 2 step 3: held 1120 copies []{{$}}
// CHECK-NEXT: point 3 step 5: held 1120 copies []{{$}}
// CHECK-NEXT: point 4 end: held 1088 copies []{{$}}
// CHECK:      remark: memory matches the parts
module @views_across_edges {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%s: tensor<8xf32>, %t: tensor<8xf32>, %w: tensor<8x16xf32>) -> (tensor<8x16xf32>) {
    %m = stablehlo.multiply %s, %s : tensor<8xf32>
    %b = stablehlo.broadcast_in_dim %m, dims = [0] : (tensor<8xf32>) -> tensor<8x16xf32>
    %c = stablehlo.broadcast_in_dim %t, dims = [0] : (tensor<8xf32>) -> tensor<8x16xf32>
    %b2 = stablehlo.custom_call @enzymexla_reshard_point(%b) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %c2 = stablehlo.custom_call @enzymexla_reshard_point(%c) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %e = stablehlo.add %b2, %c2 : tensor<8x16xf32>
    %z = stablehlo.add %e, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// A view read by a dot in a later kernel is materialized where it is
// computed. Step 0 squares a (64x128 f32, 32768 bytes) into p and returns
// u = convert(convert(p)) through f16, which the dot (step 1) reads. u is the
// step's tensor; p, whose input a is held anyway, and the f16 t are fused into
// u and hold nothing. Main's arguments are a 32768 and w 16384 (128x32), and
// the dot's result (8192 bytes), which main returns, is held at every point.
//  - steps 0 and 1: a + w + u 32768 + the dot's result = 90112.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 90112 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 90112 copies []{{$}}
// CHECK:      remark: memory matches the parts
module @materialized_view {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<64x128xf32>, %w: tensor<128x32xf32>) -> (tensor<64x32xf32>) {
    %p = stablehlo.multiply %a, %a : tensor<64x128xf32>
    %t = stablehlo.convert %p : (tensor<64x128xf32>) -> tensor<64x128xf16>
    %u = stablehlo.convert %t : (tensor<64x128xf16>) -> tensor<64x128xf32>
    %d = stablehlo.dot_general %u, %w, contracting_dims = [1] x [0] : (tensor<64x128xf32>, tensor<128x32xf32>) -> tensor<64x32xf32>
    return %d : tensor<64x32xf32>
  }
}

// -----

// A view inside a kernel body is no buffer, while one a later kernel's dot
// reads is materialized. Step 1 squares a into p, which the dot (step 3)
// reads, and reduces its negation n into partial sums r. n is fused into the
// reduction, so the body holds no buffers; p is the step's tensor, held to the
// dot. r and the dot's result (8192 bytes), which main returns, are held at
// every point.
//  - step 1: a 32768 + w 16384 + constant 4 + p 32768 + r 256 + the dot's
//    result = 90372.
// CHECK-LABEL: remark: memory: capacity none
// CHECK:      point 1 step 1: held 90372 copies []{{$}}
// CHECK:      remark: memory matches the parts
module @view_in_body {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<64x128xf32>, %w: tensor<128x32xf32>) -> (tensor<64xf32>, tensor<64x32xf32>) {
    %c = stablehlo.constant dense<0.0> : tensor<f32>
    %p = stablehlo.multiply %a, %a : tensor<64x128xf32>
    %n = stablehlo.negate %p : tensor<64x128xf32>
    %d = stablehlo.dot_general %p, %w, contracting_dims = [1] x [0] : (tensor<64x128xf32>, tensor<128x32xf32>) -> tensor<64x32xf32>
    %r = stablehlo.reduce(%n init: %c) applies stablehlo.add across dimensions = [1] : (tensor<64x128xf32>, tensor<f32>) -> tensor<64xf32>
    return %r, %d : tensor<64xf32>, tensor<64x32xf32>
  }
}

// -----

// Negative: a kernel result that is an elementwise op of several inputs is a
// tensor of its own, even when its inputs are the kernel's operands, as a
// kernel result passes at most one buffer on. Step 0 multiplies s and t
// (512 bytes each) into m, which step 2 reads: m is held from step 0 to
// step 2. Main's arguments are s, t and w, 512 bytes each, and the result
// (512 bytes), which main returns, is held at every point.
//  - steps 0 and 2: s + t + w + m + the result = 2560;
//  - end: s + t + w + the result = 2048.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2560 copies []{{$}}
// CHECK-NEXT: point 1 step 2: held 2560 copies []{{$}}
// CHECK-NEXT: point 2 end: held 2048 copies []{{$}}
// CHECK:      remark: memory matches the parts
module @negative_view_of_several_inputs_yielded {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%s: tensor<8x16xf32>, %t: tensor<8x16xf32>, %w: tensor<8x16xf32>) -> (tensor<8x16xf32>) {
    %m = stablehlo.multiply %s, %t : tensor<8x16xf32>
    %m2 = stablehlo.custom_call @enzymexla_reshard_point(%m) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.add %m2, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
