// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true event-memory-factor=0 chunk-prices=all chunk-query=true" %s -o /dev/null 2>&1 | FileCheck %s

// A term kernel whose term communicates is not chunked in the rollout: with
// logical axis 0's major digit on mesh digit 0, a test_shift of 8 x 16, whose
// halo row a permute sends to the next device of the held digit, enters the
// events as its pieces, and no piece carries a digit (chunksOf), so no chunk
// is priced. A chunk of such a kernel is still priced through its term's cut
// on the chunk mesh by distributed-print-kernel-costs
// (print_kernel_costs_chunk_term_kernels.mlir).
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: kernel step [[STEP:[0-9]+]] piece 0 {{.*}} carries []{{$}}
// CHECK-NEXT: permute step [[STEP]] piece 1 {{.*}} carries []{{$}}
// CHECK-NEXT: kernel step [[STEP]] piece 2 {{.*}} carries []{{$}}
// CHECK-NEXT: kernel step [[STEP]] piece 3 {{.*}} carries []{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK-NOT: {{^  event [0-9]+ }}
func.func @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = distributed.Term "test_shift"(%a) roles <([i, j])->([i, j]) {i=8, j=16}> : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
