// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// Kernel buffers in the memory account: a value a kernel's body makes and
// reads itself is held from its op through its last reader in the body, and
// the kernel's point adds the most such values hold at one op. Every tensor is
// 8x16 f32 (512 bytes); the plan shards the rows (logical axis 0) on both mesh
// digits, so each tile is 128 bytes. The ops making buffers have two inputs, as
// one-input elementwise ops are fused views, which hold none
// (print_lns_memory_views.mlir).

// A chain m = a*a, e = m*m, s = e+e, r = s + a: at most two of m, e, s
// are live at one op, so the buffers hold 256. Held: a 128 + r 128 + 256.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 512 buffers 256 copies []{{$}}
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

// A fork: m feeds both e = m*m and s = m+m, so m, e and s are live at s, and
// e, s and their sum t at the sum. The buffers hold three tiles, 384. Held:
// a 128 + r 128 + 384.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 640 buffers 384 copies []{{$}}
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
