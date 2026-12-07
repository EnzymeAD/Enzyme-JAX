// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s

// Held slices in the memory account. A stack of 8 layers (8x16 f32, 512
// bytes) is read by two one-layer slices (1x16, 64 bytes each) and a multiply
// of the whole stack. The plan shards the layers (logical axis 0) on both mesh
// digits, so each device holds 2 layers (128 bytes). Each slice leaves a
// partial window, which its reduction edge sums into a window copy; no device
// gathers the stack. Main returns the windows and the product, so the
// product, the edges' copies and the partial windows before them are held at
// every point:
//  - the slices' kernel: stack 128 + two partial windows 64 + 64 + product
//    128 + the edges' copies 64 + 64 = 512;
//  - the multiply: 512;
//  - end: 512.
// CHECK: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 512 copies [{{[0-9]+}}:64 {{[0-9]+}}:64]{{$}}
// CHECK-NEXT: point 1 step 1: held 512 copies [{{[0-9]+}}:64 {{[0-9]+}}:64]{{$}}
// CHECK-NEXT: point 2 end: held 512 copies [{{[0-9]+}}:64 {{[0-9]+}}:64]{{$}}
// CHECK: remark: memory matches the parts
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(%stack: tensor<8x16xf32>) -> (tensor<1x16xf32>, tensor<1x16xf32>, tensor<8x16xf32>) {
    %0 = stablehlo.slice %stack [2:3, 0:16] : (tensor<8x16xf32>) -> tensor<1x16xf32>
    %1 = stablehlo.slice %stack [5:6, 0:16] : (tensor<8x16xf32>) -> tensor<1x16xf32>
    %2 = stablehlo.multiply %stack, %stack : tensor<8x16xf32>
    return %0, %1, %2 : tensor<1x16xf32>, tensor<1x16xf32>, tensor<8x16xf32>
  }
}
