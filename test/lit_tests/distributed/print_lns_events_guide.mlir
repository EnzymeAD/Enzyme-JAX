// Two batched 16-point ffts, @main's two units, on a 2x2x2 mesh whose first
// axis has a slower link than the other two, priced from their mask frontiers
// (unit-plans=guide). The devices are slow enough that each unit shards its
// compute over its free mesh digits rather than gather and run alone.

// events: the plan shards the first fft's batch on mesh digit 0 and the
// second's on mesh digit 2, so the units have the same frontier key on
// renamed axes: the first's mask on mesh digits 1 and 2, the second's on 0
// and 1. The first unit solves the frontier, and the second is priced from it
// at its own links. Each unit's events are its plan's terms in order: runs as
// kernel events, each relayout's steps between them, each term reading the
// one before. The second unit's steps are moved onto its own mask digits, so
// none is on mesh digit 2, which holds its batch. The times alone match the
// sum of parts, which is the units' prices.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;4 binding=0,2 events=true unit-plans=guide" %s -o /dev/null 2> %t.events
// RUN: FileCheck %s --check-prefix=EVENTS < %t.events
// EVENTS:      remark: events{{$}}
// EVENTS-NEXT: event 0: {{[a-z-]+}} step 2 term 0 chain 0 {{.*}} digits [{{[12]( [12])*}}] after input
// EVENTS-NEXT: event 1: {{[a-z-]+}} step 2 term 0 chain 1 {{.*}} digits [{{[12]( [12])*}}] after 0
// EVENTS-NEXT: event 2: kernel step 2 term 1 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [1]
// EVENTS-NEXT: event 3: {{[a-z-]+}} step 2 term 2 chain 0 {{.*}} digits [{{[12]( [12])*}}] after 2
// EVENTS-NEXT: event 4: {{[a-z-]+}} step 2 term 2 chain 1 {{.*}} digits [{{[12]( [12])*}}] after 3
// EVENTS-NEXT: event 5: kernel step 2 term 3 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [4]
// EVENTS-NEXT: event 6: {{[a-z-]+}} step 2 term 4 chain 0 {{.*}} digits [{{[12]( [12])*}}] after 5
// EVENTS-NEXT: event 7: {{[a-z-]+}} step 2 term 4 chain 1 {{.*}} digits [{{[12]( [12])*}}] after 6
// EVENTS-NEXT: event 8: {{[a-z-]+}} step 3 term 0 chain 0 {{.*}} digits [{{[01]( [01])*}}] after input
// EVENTS-NEXT: event 9: {{[a-z-]+}} step 3 term 0 chain 1 {{.*}} digits [{{[01]( [01])*}}] after 8
// EVENTS-NEXT: event 10: kernel step 3 term 1 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [9]
// EVENTS-NEXT: event 11: {{[a-z-]+}} step 3 term 2 chain 0 {{.*}} digits [{{[01]( [01])*}}] after 10
// EVENTS-NEXT: event 12: {{[a-z-]+}} step 3 term 2 chain 1 {{.*}} digits [{{[01]( [01])*}}] after 11
// EVENTS-NEXT: event 13: kernel step 3 term 3 seconds {{[0-9.e-]+}} bytes {{[0-9]+}} inputs [12]
// EVENTS-NEXT: event 14: {{[a-z-]+}} step 3 term 4 chain 0 {{.*}} digits [{{[01]( [01])*}}] after 13
// EVENTS-NEXT: event 15: {{[a-z-]+}} step 3 term 4 chain 1 {{.*}} digits [{{[01]( [01])*}}] after 14
// EVENTS-NEXT: event 16: kernel step 4 seconds 0 bytes 0 inputs [7 15]
// EVENTS:      remark: events match the sum of parts

// The second unit's relayouts cross the slow link and the first's don't, so
// the two prices differ.
// RUN: awk '$1 == "event" && $3 != "kernel" { for (i = 1; i <= NF; i++) if ($i == "latency") sum[$5] += $(i + 1) } END { print "relayouts", (sum[2] != sum[3] ? "differ" : "equal") }' %t.events | FileCheck %s --check-prefix=LINKS
// LINKS: relayouts differ

// owners: with both ffts' first transformed axes (2 and 6) in group 2 on mesh
// digit 2, each unit's relayout on that digit is owned by its own member of
// the group: axis 2 for the first unit, axis 6 for the second.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 2.0e-6], device_flops = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;4;2,6 binding=1,0,2 rollout=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNERS
// OWNERS: remark: rollout time
// OWNERS: owners [2@2:1.00]{{$}}
// OWNERS: owners [6@2:1.00]{{$}}

// invalid: the guide prices only what the rollout reads.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=0 binding=0 leaf=true unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=INVALID
// INVALID: error: unit-plans=guide prices only events, rollout, heuristics and gains
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=0 binding=0 events=true unit-plans=explored" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNKNOWN
// UNKNOWN: error: unknown unit-plans 'explored' (known: fixed, guide, sparse)

func.func @main(%a: tensor<4x16xcomplex<f32>>, %b: tensor<4x16xcomplex<f32>>) -> (tensor<4x16xcomplex<f32>>, tensor<4x16xcomplex<f32>>) {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  %1 = stablehlo.fft %b, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0, %1 : tensor<4x16xcomplex<f32>>, tensor<4x16xcomplex<f32>>
}
