// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// A large intermediate made and consumed inside one kernel counts. The kernel
// broadcasts a (8x16 f32, 512 bytes) to b (8x16x4, 2048 bytes), squares it
// into s, doubles that into d and reduces d back to r (512 bytes). b and s
// are fused views (FusionViews.h): b reads a, and s reads a, held anyway.
// d keeps its buffer, as s is read no later than d's op, and never leaves the
// kernel: buffers 2048.
// Nothing is sharded. The reduction's init constant is its own kernel's 4-byte
// result. r, which main returns, is held at every point.
//  - the constant's kernel: a 512 + init 4 + r 512 = 1028;
//  - the kernel: a 512 + init 4 + r 512 + buffers 2048 = 3076;
//  - end: a 512 + r 512 = 1024.
// CHECK: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1028 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 3076 buffers 2048 copies []{{$}}
// CHECK-NEXT: point 2 end: held 1024 copies []{{$}}
// CHECK: remark: memory matches the parts
module @buffers_broadcast {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %b = stablehlo.broadcast_in_dim %a, dims = [0, 1] : (tensor<8x16xf32>) -> tensor<8x16x4xf32>
    %s = stablehlo.multiply %b, %b : tensor<8x16x4xf32>
    %d = stablehlo.add %s, %s : tensor<8x16x4xf32>
    %r = stablehlo.reduce(%d init: %zero) applies stablehlo.add across dimensions = [2] : (tensor<8x16x4xf32>, tensor<f32>) -> tensor<8x16xf32>
    return %r : tensor<8x16xf32>
  }
}
