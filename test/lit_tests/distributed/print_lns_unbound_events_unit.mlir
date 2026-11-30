// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 5.0e10], axis_latencies = [2.0e-6, 1.0e-5], launch_latency = 4.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 unbound-events=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s

// unbound_unit: a 64-point fft unit with a digit of its input (logical axis 1)
// in one group, bound first-fit to mesh digit 0 (see
// print_lns_events_unit.mlir). Its relayout terms' steps are priced at the
// median link (4000 + 6000 ns, where the first axis's own link gives
// 4000 + 2000) and carry the group's shares; its dft and twiddle terms are
// kernel events with none.
// CHECK: remark: unbound events binding [0] median link: bandwidth 75 B/ns round latency 6000 ns
// CHECK-NEXT: event 0: kernel step 1 term 0
// CHECK-NEXT: event 1: kernel step 1 term 1
// CHECK-NEXT: event 2: all-to-all step 1 term 2 chain 0 latency 10000 ns volume [0:128] digits [0] after 1
// CHECK-NEXT: shares [0: 1 rounds 128 B]
// CHECK-NEXT: event 3: kernel step 1 term 3
// CHECK:      event 14: all-gather step 1 term 14 chain 0 latency 10000 ns volume [0:256] digits [0] after 13
// CHECK-NEXT: shares [0: 1 rounds 256 B]
// CHECK-NEXT: event 15: kernel step 1 term 15
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
