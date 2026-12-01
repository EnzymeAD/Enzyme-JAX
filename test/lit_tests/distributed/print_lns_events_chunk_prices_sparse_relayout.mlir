// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true unit-plans=sparse chunk-prices=all" %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not="chunk prices"

// A chunk of a sparse unit's relayout can't be priced: its re-plan needs the
// relayout's two layouts, which the unit's entry doesn't keep. The 2 x 16 fft
// of print_lns_events_classes.mlir's term_carries_own_batch has an all-gather
// between its two terms that carries digits, so asking for every carried
// digit's chunk reaches it.
// CHECK: remark: events{{$}}
// CHECK: all-gather step 1 term {{[0-9]+}} {{.*}} carries [s1.d{{.*}}]{{$}}
// CHECK: error: a chunk of a sparse unit's relayout can't be re-planned: its plan's layouts aren't kept
func.func @main(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2, 16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}
