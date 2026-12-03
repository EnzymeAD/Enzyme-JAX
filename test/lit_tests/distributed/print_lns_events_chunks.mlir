// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks=true event-memory-factor=0 unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7], overlap = \"none\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks=true event-memory-factor=0 unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NONE
// RUN: not enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --distributed-print-plan-digits="plan=1 binding=0 chunks=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEEDS_ROLLOUT
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks=true chunks-judge=true event-memory-factor=0 unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=JUDGE
// RUN: not enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks-judge=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEEDS_CHUNKS
// RUN: not enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks-write=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=NEEDS_CHUNKS_WRITE

// The chunk runs the plan search estimates a bound plan with, on a mesh that
// sets no overlap and so overlaps the chunks the program emits: the carried
// digits, the stalls with the screen's outcome, the candidates and runs at the
// stalls served, and the simulated and estimated times. The links move 10
// bytes per microsecond, so the collectives stall the device. What runs form
// is the planner's (test_chunk_runs.mlir); these cases check what the print
// reports. NONE sets overlap `none`, under which nothing is chunked.

// chunks_reduce: an exponential and a reduce over the held dimension 1, an
// all-reduce, and a multiply. Each carries axis 0's local digit, the
// all-reduce stalls the multiply, and the stall is on the critical path.
// CHECK-LABEL: remark: chunks{{$}}
// CHECK-NEXT: event 1: carries [0@1x64]{{$}}
// CHECK-NEXT: event 2: carries [0@1x64]{{$}}
// CHECK-NEXT: event 3: carries [0@1x64]{{$}}
// CHECK-NEXT: stall 3 on 2: E [[E:[0-9.e+]+]] dependencies [[E]] recoverable [[E]] served{{$}}
// CHECK-NEXT: candidate at 3: producer 0@1x64 k 2 budget {{[0-9.e+]+}} items [1 2] g {{-?[0-9.e+]+}}{{$}}
// CHECK: candidate at 3: two-sided 0@1x64 k 8 budget {{[0-9.e+]+}} items [1 2 3] g {{-?[0-9.e+]+}}{{$}}
// CHECK: at 3: {{run 0 kept|no run}}{{$}}
// CHECK: T_sim {{[0-9.e+]+}} T_est {{[0-9.e+]+}}{{$}}
// With chunks-judge (the JUDGE lines of each case), the runs the estimate
// kept are judged as the search judges its finalists: the judged time, the
// rounds simulated and the kept runs pruned.
// JUDGE-LABEL: remark: chunks{{$}}
// JUDGE: T_sim {{[0-9.e+]+}} T_est {{[0-9.e+]+}}{{$}}
// JUDGE-NEXT: judged {{[0-9.e+]+}} rounds {{[0-3]}} pruned [{{[0-9 ]*}}]{{$}}
// NONE-LABEL: remark: chunks: overlap none{{$}}
func.func @main(%a: tensor<64x512xf32>, %b: tensor<64xf32>) -> tensor<64xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %e = stablehlo.exponential %a : tensor<64x512xf32>
  %0 = stablehlo.reduce(%e init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<64x512xf32>, tensor<f32>) -> tensor<64xf32>
  %1 = stablehlo.multiply %0, %b : tensor<64xf32>
  %2 = stablehlo.sine %1 : tensor<64xf32>
  return %2 : tensor<64xf32>
}

// -----

// chunks_dft_unit: the 64-point fft unit of print_lns_events_chunk_prices.mlir
// under its fixed plan. A carried digit prints both its names where they
// differ: the first dft term reads axis 1's local elements as 1@1 and writes
// them as the plan's digit s1.d2. A run's item using a digit other than the
// run's says which.
// CHECK-LABEL: remark: chunks{{$}}
// CHECK-NEXT: event 0: carries [1@1>s1.d2x8 2@1>s1.d3x2]{{$}}
// CHECK: stall 3 on 2: E {{[0-9.e+]+}} dependencies {{[0-9.e+]+}} recoverable {{[0-9.e+]+}} served{{$}}
// CHECK: candidate at 3: two-sided s1.d2x8 k 2 budget {{[0-9.e+]+}} items [0 1 2 3 4] g {{-?[0-9.e+]+}}{{$}}
// CHECK: run 0 s1.d2x8: [0:{{[248]}}(1@1>s1.d2x8) 1:{{[248]}} 2:{{[248]}}{{.*}}] {{kept|dropped|not kept}}{{$}}
// CHECK: T_sim {{[0-9.e+]+}} T_est {{[0-9.e+]+}}{{$}}
// JUDGE-LABEL: remark: chunks{{$}}
// JUDGE: T_sim {{[0-9.e+]+}} T_est {{[0-9.e+]+}}{{$}}
// JUDGE-NEXT: judged {{[0-9.e+]+}} rounds {{[0-3]}} pruned [{{[0-9 ]*}}]{{$}}
// NONE-LABEL: remark: chunks: overlap none{{$}}
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}

// -----

// chunks_call_boundary: the multiply the all-reduce stalls is the last kernel
// of main's call instance before a call into @tail (event 4, in call 1). A
// callee's body is shared by its calls, so no run crosses into it: the
// consumer walks stop at the multiply although @tail carries the digit.
// CHECK-LABEL: remark: chunks{{$}}
// CHECK: event 4: carries [0@1x64 1@1x256]{{$}}
// CHECK: stall 3 on 2: E {{[0-9.e+]+}} dependencies {{[0-9.e+]+}} recoverable {{[0-9.e+]+}} served{{$}}
// CHECK-NOT: items [{{[0-9 ]*}}4]
// CHECK: candidate at 3: two-sided 0@1x64 k 2 budget {{[0-9.e+]+}} items [1 2 3] g {{-?[0-9.e+]+}}{{$}}
// CHECK-NEXT: candidate at 3: consumer 0@1x64 k 2 budget {{[0-9.e+]+}} items [2 3] g {{-?[0-9.e+]+}}{{$}}
// CHECK-NOT: items [{{[0-9 ]*}}4]
// CHECK: at 3:
// JUDGE-LABEL: remark: chunks{{$}}
// JUDGE: T_sim {{[0-9.e+]+}} T_est {{[0-9.e+]+}}{{$}}
// JUDGE-NEXT: judged {{[0-9.e+]+}} rounds {{[0-3]}} pruned [{{[0-9 ]*}}]{{$}}
// NONE-LABEL: remark: chunks: overlap none{{$}}
func.func private @tail(%x: tensor<64xf32>, %a: tensor<64x512xf32>) -> tensor<64x512xf32> {
  %0 = stablehlo.broadcast_in_dim %x, dims = [0] : (tensor<64xf32>) -> tensor<64x512xf32>
  %1 = stablehlo.multiply %0, %a : tensor<64x512xf32>
  %2 = stablehlo.sine %1 : tensor<64x512xf32>
  return %2 : tensor<64x512xf32>
}
func.func @main(%a: tensor<64x512xf32>, %b: tensor<64xf32>) -> tensor<64x512xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %e = stablehlo.exponential %a : tensor<64x512xf32>
  %0 = stablehlo.reduce(%e init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<64x512xf32>, tensor<f32>) -> tensor<64xf32>
  %1 = stablehlo.multiply %0, %b : tensor<64xf32>
  %4 = func.call @tail(%1, %a) : (tensor<64xf32>, tensor<64x512xf32>) -> tensor<64x512xf32>
  return %4 : tensor<64x512xf32>
}

// NEEDS_ROLLOUT: error: chunks needs rollout

// NEEDS_CHUNKS: error: chunks-judge needs chunks
// NEEDS_CHUNKS_WRITE: error: chunks-write needs chunks
