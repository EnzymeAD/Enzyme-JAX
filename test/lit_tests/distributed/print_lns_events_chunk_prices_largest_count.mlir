// RUN: rm -rf %t.emit %t.backend
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=0:1@1x32 dump-kernel-modules-to=%t.emit" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<4x4xf32>' %t.emit/*.mlir | count 1
// RUN: ls %t.emit | count 2
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=0:1@1x32 chunk-overlap=backend dump-kernel-modules-to=%t.backend" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BACKEND
// RUN: ls %t.backend | count 1

// An add and multiply of 4 x 64 tensors with logical axis 1's major digit on
// mesh digit 0: the kernel, 3072 ns at its 4 x 32 tile, carries axis 1's
// local digit of extent 32.

// query_at_largest_count: the chunk is queried at the largest count within
// max-chunks, 8, which is below the digit's extent of 32: its module reads a
// 4 x 4 tile, the only module beside the whole kernel's 4 x 32, and the
// chord runs through it at every count, c(8) being the query itself.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 seconds 3072 {{.*}} carries [0@1x4 1@1x32]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1x32: kernel K 8 query 384{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK-NEXT: event 0 1@1x32: c1 3072 K 8 cK 384 w 0 c(2) 1536 c(4) 768 c(8) 384{{$}}
// CHECK-LABEL: remark: chunk study pairs 1 legal counts [3:1]

// whole_share_under_backend: under chunk-overlap=backend, a backend that
// streams by itself, nothing is queried and no chunk module is lowered: the
// far end is the whole's share, c1 / 8, so the chord gives c1 / k at every
// count.
// BACKEND-LABEL: remark: chunk prices
// BACKEND-NEXT: event 0 1@1x32: kernel K 8 not queried{{$}}
// BACKEND-LABEL: remark: chunk chords
// BACKEND-NEXT: event 0 1@1x32: c1 3072 K 8 cK 384 w 0 c(2) 1536 c(4) 768 c(8) 384{{$}}
// BACKEND-LABEL: remark: chunk study pairs 0
func.func @main(%a: tensor<4x64xf32>, %b: tensor<4x64xf32>) -> tensor<4x64xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x64xf32>
  %1 = stablehlo.multiply %0, %b : tensor<4x64xf32>
  return %1 : tensor<4x64xf32>
}
