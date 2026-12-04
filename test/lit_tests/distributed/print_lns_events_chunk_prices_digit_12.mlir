// RUN: rm -rf %t.emit
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=0:1@1x12 dump-kernel-modules-to=%t.emit" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<4x3xf32>' %t.emit/*.mlir | count 1
// RUN: ls %t.emit | count 2

// An add and multiply of 4 x 24 tensors with logical axis 1's major digit on
// mesh digit 0: the kernel carries axis 1's local digit of 12 (2 x 2 x 3). It
// is priced at the largest count it allows, 4 (12 is past max-chunks 8, and 3
// and 6 aren't prefix products of its primes): its chunk module reads a 4 x 3
// tile.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1x12: kernel K 4 query 288{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 0 1@1x12: c1 1152 K 4 cK 288 w 0 c(2) 576 c(4) 288{{$}}
func.func @main(%a: tensor<4x24xf32>, %b: tensor<4x24xf32>) -> tensor<4x24xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x24xf32>
  %1 = stablehlo.multiply %0, %b : tensor<4x24xf32>
  return %1 : tensor<4x24xf32>
}
