// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>] {axis_collectives_in_flight = [2], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0;1;2 binding=0,1,2 rollout=true schedule-rollout=true" %S/print_lns_rollout_three_dots.mlir.txt -o /dev/null 2>&1 | FileCheck %s
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh8 device_target \"cpu\" axes [!distributed.physical_comm_axis<8, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --distributed-print-plan-digits="plan=0;1;2 binding=0,1,2 schedule-rollout=true" %S/print_lns_rollout_three_dots.mlir.txt -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEEDS_ROLLOUT

// schedule-rollout reports the schedule and its times beside the list order's, one part per line.
// CHECK: remark: schedule rollout 12000 ns -> {{[0-9]+}} ns ({{-?[0-9.]+}}%), model 12000 ns -> {{[0-9]+}} ns{{$}}
// CHECK-NEXT: passes [{{[0-9]+}} held {{[0-9]+}} biting {{[0-9]+}} bites {{[0-9]+}}{{.*}}] chosen {{[0-9]+}}{{$}}
// CHECK-NEXT: moved {{[0-9]+}} of 4, largest move {{[0-9]+}}, pairs broken {{[0-9]+}} of {{[0-9]+}}{{$}}
// CHECK-NEXT: holds [{{.*}}]{{$}}
// CHECK-NEXT: held bytes peak list {{[0-9]+}} scheduled {{[0-9]+}} account {{[0-9]+}}{{$}}
// CHECK-NEXT: cpu schedule {{[0-9.]+}} us rollout {{[0-9.]+}} us{{$}}

// schedule-rollout needs the rollout it schedules.
// NEEDS_ROLLOUT: error: schedule-rollout needs rollout
