// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=OWNER_UNIT

// events_unit: a 64-point fft unit with a digit of its input (logical axis 1)
// on mesh digit 0, whose fixed plan exchanges that digit between its dft
// stages (see print_plan_digits_unit_slot_conflicts.mlir's leaf_unit). The
// unit is its plan's terms in order: dft and twiddle terms as kernel events,
// each charged the unit kernel's bytes, and each relayout term as its
// collective's steps. Each term reads the one before, and the identity edge
// into the unit (step 0) has no events. The times alone match the unit's
// price, which sums its relayouts' rounded durations, to within the rounding
// of its five steps.
// CHECK: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 1 term 0 seconds {{[0-9.e-]+}} bytes 768 inputs []
// CHECK-NEXT: event 1: kernel step 1 term 1 seconds {{[0-9.e-]+}} bytes 768 inputs [0]
// CHECK-NEXT: event 2: all-to-all step 1 term 2 chain 0 latency 6000 ns volume [0:128] digits [0] after 1
// CHECK-NEXT: event 3: kernel step 1 term 3 seconds {{[0-9.e-]+}} bytes 768 inputs [2]
// CHECK:      event 14: all-gather step 1 term 14 chain 0 latency 6000 ns volume [0:256] digits [0] after 13
// CHECK-NEXT: event 15: kernel step 1 term 15 seconds {{[0-9.e-]+}} bytes 768 inputs [14]
// CHECK-NEXT: event 16: kernel step 2 seconds 0 bytes 0 inputs [15]
// CHECK: remark: events match the sum of parts

// owner_unit: the unit's relayout terms move between the unit's own layouts,
// so each is owned by the unit's slots in the group on its mesh digit: axis 1
// in group 0, whole.
// OWNER_UNIT: remark: rollout time
// OWNER_UNIT: event 2: {{.*}} owners [1@0:1.00]{{$}}
// OWNER_UNIT: event 14: {{.*}} owners [1@0:1.00]{{$}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
