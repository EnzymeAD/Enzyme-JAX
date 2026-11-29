// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true event-memory-factor=0 chunk-prices=all chunk-query=true" %s -o /dev/null 2>&1 | FileCheck %s

// The price of one chunk of a term kernel whose term communicates, with
// logical axis 0's major digit on mesh digit 0: a test_shift of 8 x 16, whose
// halo row a permute sends to the next device of the held digit. A chunk along
// axis 1's sixteen local elements is priced through the term's cut on the
// chunk mesh, its permute from the summary at the chunk's bytes: the launch
// and one round, 6000 ns, then its runs. That is far from the kernel's time
// over k, which splits the permute's fixed cost across the chunks.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1x16: kernel over-k {{[0-9.]+}} query 6080 differs{{$}}
func.func @main(%a: tensor<8x16xf32>) -> tensor<8x16xf32> {
  %0 = distributed.Term "test_shift"(%a) roles <([i, j])->([i, j]) {i=8, j=16}> : (tensor<8x16xf32>) -> tensor<8x16xf32>
  return %0 : tensor<8x16xf32>
}
