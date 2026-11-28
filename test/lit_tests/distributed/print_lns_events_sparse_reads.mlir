// A sparse unit's events are wired by what its terms read. The input is two
// chained affine scans (search_lns_sparse_refused.mlir's, twice), each a
// unit. Whatever plan the deriver answers with, the second unit's terms wait,
// directly or through earlier terms, on the first unit's output, and each
// unit hands its reader one output event. No plan, price or event number is
// pinned.

// reads: no event of the second unit starts from nothing (a kernel event
// with no inputs, or a step with no supplier), the end waits on one event,
// and the times alone still match the sum of parts.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=READS
// READS: remark: events{{$}}
// READS-NOT: step 2 {{.*}}{{inputs \[\]|after input}}
// READS: kernel step 3 seconds 0 bytes 0 inputs [{{[0-9]+}}] carries [{{.*}}]{{$}}
// READS: remark: events match the sum of parts

func.func @main(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  %1 = distributed.Term "scan"(%0) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %1 : tensor<16x2xf32>
}
