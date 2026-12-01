// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=1:0@1x4" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CARRIED
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=0:1@1x2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFUSED --implicit-check-not="chunk prices"
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 chunk-prices=1:1@1x2 chunk-overlap=backend" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BACKEND-REFUSED --implicit-check-not="chunk prices"

// Chunk prices asked for one event and digit at a time: a sort along
// dimension 1 (logical axis 1, its major digit held), whose edge all-gathers
// axis 1's held digit and leaves axis 0 local, so both the edge (event 0) and
// the sort (event 1) carry axis 0 alone.

// The sort's chunk along axis 0 is priced at 4 chunks, and nothing else is.
// CARRIED: remark: chunk prices
// CARRIED-NEXT: event 1 0@1x4: kernel K 4 query 64{{$}}
// CARRIED-NOT: {{^  event}}
// CARRIED: remark: chunk chords

// The all-gather moves axis 1's digit, so a chunk along it is refused.
// REFUSED: error: the event doesn't carry 1@1x2; it carries [0@1x4]

// Under chunk-overlap=backend, where no kernel chunk is queried, asking the
// sort for a digit it doesn't carry is the same error.
// BACKEND-REFUSED: error: the event doesn't carry 1@1x2; it carries [0@1x4]
func.func @main(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = "stablehlo.sort"(%a) ({
  ^bb0(%x: tensor<f32>, %y: tensor<f32>):
    %less = stablehlo.compare LT, %x, %y : (tensor<f32>, tensor<f32>) -> tensor<i1>
    stablehlo.return %less : tensor<i1>
  }) {dimension = 1 : i64, is_stable = false} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
