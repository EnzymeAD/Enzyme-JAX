// RUN: rm -rf %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true unit-plans=sparse chunk-prices=2:s1.d2>2@1x2 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<1x16xcomplex<f32>>' %t.dir/*.mlir | count 1
// RUN: grep -l 'func.func @kernel(%arg0: tensor<1x16xcomplex<f32>>' %t.dir/*.mlir | xargs cat | FileCheck %s --check-prefix=MODULE

// unit_term_chunk_has_glue (sparse plan): as under a fixed plan, a unit
// term's chunk is its kernel with its glue, from the unit's sparse plan laid
// out again. The 2 x 16 fft of print_lns_events_chunk_prices_sparse_relayout.mlir
// ends with a dft term along the rows (event 2) whose kernel reads its operand
// in the unit's view, 2 x 16, and transposes it to the term's own, 16 x 2,
// with the rows' digit last. Its chunk along that digit, in 2, reads a 1 x 16
// tile, transposes it to the term's 16 x 1, applies the fft and transposes
// back. The term alone would read 16 x 1 and transpose nothing.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 2 s1.d2>2@1x2: kernel K 2 query {{[0-9.e+-]+}}{{$}}
// MODULE-LABEL: func.func @kernel(
// MODULE-SAME: %{{.*}}: tensor<1x16xcomplex<f32>>, %{{.*}}: tensor<ui32>) -> tensor<1x16xcomplex<f32>>
// MODULE: stablehlo.transpose
// MODULE: stablehlo.fft %{{.*}}, type = FFT, length = [16] : (tensor<16xcomplex<f32>>)
// MODULE: stablehlo.transpose
func.func @main(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [2, 16] : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}
