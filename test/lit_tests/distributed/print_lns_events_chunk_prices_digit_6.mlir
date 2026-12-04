// RUN: rm -rf %t.emit
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=0:1@1x6 dump-kernel-modules-to=%t.emit" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<4x1xf32>' %t.emit/*.mlir | count 1
// RUN: ls %t.emit | count 2

// An add and multiply of 4 x 12 tensors with logical axis 1's major digit on
// mesh digit 0: the kernel carries axis 1's local digit of 6 (2 x 3). It is
// priced at the largest count it allows, 6, the whole digit: its chunk module
// reads a 4 x 1 tile, and the chord runs through 2 and 6.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1x6: kernel K 6 query 96{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 0 1@1x6: c1 576 K 6 cK 96 w 0 c(2) 288 c(6) 96{{$}}
func.func @main(%a: tensor<4x12xf32>, %b: tensor<4x12xf32>) -> tensor<4x12xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x12xf32>
  %1 = stablehlo.multiply %0, %b : tensor<4x12xf32>
  return %1 : tensor<4x12xf32>
}
