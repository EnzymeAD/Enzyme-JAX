// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// An optimization barrier's result is the buffer of the value it passes
// through, so the memory account holds no second tensor for it. The program:
// k1 doubles main's argument a into x, the barrier's kernel passes x through
// as b, and k3 adds b * b and x into y, which main returns. Every tensor is
// 8x16 f32, 512 bytes, and nothing is sharded. x is held from k1 to k3, read
// both directly and as b; b adds nothing. y, which main returns, is held at
// every point. b * b is a fused view (FusionViews.h), as k3's operand b is
// held anyway, so k3 holds no buffer:
//  - k1: a + x + y = 1536;
//  - barrier: a + x + y = 1536;
//  - k3: a + x + y = 1536;
//  - end: a + y = 1024.
// CHECK: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1536 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1536 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 1536 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1024 copies []{{$}}
// CHECK: remark: memory matches the parts
module @barrier_memory {
  func.func public @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %x = stablehlo.add %a, %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.multiply %b, %b : tensor<8x16xf32>
    %y = stablehlo.add %z, %x : tensor<8x16xf32>
    return %y : tensor<8x16xf32>
  }
}
