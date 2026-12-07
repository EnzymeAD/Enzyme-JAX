// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// Kernel buffers in the memory account: a value a kernel's body makes and
// reads itself is held from its op through its last reader in the body, and
// the kernel's point adds the most such values hold at one op. Elementwise
// ops of the kernel's operands make none: the kernel holds its operands
// throughout, so each such op is a fused view (FusionViews.h) that extends
// nothing, and its readers read the operands. Every tensor is 8x16 f32 (512
// bytes); the plan shards the rows (logical axis 0) on both mesh digits, so
// each tile is 128 bytes.

// A chain m = a*a, e = m*m, s = e+e, r = s + a is one fused view of a: no
// buffers. Held: a 128 + r 128, which main returns, at every point.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 256 copies []{{$}}
// CHECK-NEXT: point 1 end: held 256 copies []{{$}}
// CHECK: remark: memory matches the parts
module @buffers_chain {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %m = stablehlo.multiply %a, %a : tensor<8x16xf32>
    %e = stablehlo.multiply %m, %m : tensor<8x16xf32>
    %s = stablehlo.add %e, %e : tensor<8x16xf32>
    %r = stablehlo.add %s, %a : tensor<8x16xf32>
    return %r : tensor<8x16xf32>
  }
}

// -----

// A fork: m feeds both e = m*m and s = m+m, whose sum t is added to a. Every
// op is a fused view of a, so the fork holds no buffers either. Held: a 128 +
// r 128.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 256 copies []{{$}}
// CHECK-NEXT: point 1 end: held 256 copies []{{$}}
// CHECK: remark: memory matches the parts
module @buffers_fork {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %m = stablehlo.multiply %a, %a : tensor<8x16xf32>
    %e = stablehlo.multiply %m, %m : tensor<8x16xf32>
    %s = stablehlo.add %m, %m : tensor<8x16xf32>
    %t = stablehlo.add %e, %s : tensor<8x16xf32>
    %r = stablehlo.add %t, %a : tensor<8x16xf32>
    return %r : tensor<8x16xf32>
  }
}

// -----

// Negative: m is both read in the body and returned, so it is a kernel result
// held by its own rule and no buffer. The kernel holds a 128 + m 128 + e 128
// and prints no buffers.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 384 copies []{{$}}
// CHECK-NEXT: point 1 end: held 384 copies []{{$}}
// CHECK: remark: memory matches the parts
module @no_buffers_returned_value {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%a: tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %m = stablehlo.multiply %a, %a : tensor<8x16xf32>
    %e = stablehlo.multiply %m, %m : tensor<8x16xf32>
    return %m, %e : tensor<8x16xf32>, tensor<8x16xf32>
  }
}
