// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true unit-plans=sparse chunk-prices=all" %s -o /dev/null 2>&1 | FileCheck %s

// A chunk of a sparse unit's relayout is re-planned from the unit's plan laid
// out again from its text, as the manifest lays it out. The 2 x 16 fft of
// print_lns_events_classes.mlir's term_carries_own_batch has an all-gather
// between its two terms that carries digits; it is the handoff between the
// plan's two segments. Along each digit, at 2 chunks, it gathers half the
// bytes. The
// terms' chunks are their kernels' on the chunk mesh, read from the same
// layout, which is made once.
// CHECK-LABEL: remark: events{{$}}
// CHECK: event 1: all-gather step 1 term 2 {{.*}} carries [s1.d4>s1.d2x2 {{.*}}]{{$}}
// CHECK-LABEL: remark: chunk prices
// CHECK: event 0 1@4>s1.d6x2: kernel K 2 query {{[0-9.e+-]+}}{{$}}
// CHECK: event 1 s1.d4>s1.d2x2: collective K 2 chunk {{[0-9]+}} ns [all-gather in 64 out 128 {{[0-9]+}} ns] whole {{[0-9]+}} ns [all-gather in 128 out 256 {{[0-9]+}} ns]{{$}}
// CHECK-LABEL: remark: chunk chords
// CHECK: event 0 1@4>s1.d6x2: c1 {{[0-9.e+-]+}} K 2 cK {{[0-9.e+-]+}} w {{[0-9.e+-]+}} c(2) {{[0-9.e+-]+}}{{$}}
// CHECK-LABEL: remark: chunk study
// CHECK-SAME: layouts 1{{$}}
func.func @main(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2, 16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}
