// RUN: rm -rf %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 unit-plans=fixed chunk-prices=0:1@1>s1.d2x32 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<16xcomplex<f32>>' %t.dir/*.mlir | count 1
// RUN: grep -l 'func.func @kernel(%arg0: tensor<16xcomplex<f32>>' %t.dir/*.mlir | xargs cat | FileCheck %s --check-prefix=MODULE

// unit_term_chunk_split_digit: a unit term's digit longer than max-chunks is
// chunked by its major part. The 256-point fft's first dft term (event 0)
// reads axis 1's 32 local elements as the plan's digit s1.d2; its chunk at 8
// splits s1.d2 into a major part of 8, on the chunk axis, and a rest of 4 in
// every view of the term, so the kernel reads 16 elements where the whole
// reads 128, and its glue regroups them into the term's view with the rest
// of 4 in place of 32. An eighth of the whole, 6144 / 8.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 0 1@1>s1.d2x32: kernel K 8 query 768{{$}}
// MODULE-LABEL: func.func @kernel(
// MODULE-SAME: %{{.*}}: tensor<16xcomplex<f32>>, %{{.*}}: tensor<ui32>) -> tensor<2x1x4x2xcomplex<f32>>
// MODULE: stablehlo.fft
func.func @main(%a: tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [256] : (tensor<256xcomplex<f32>>) -> tensor<256xcomplex<f32>>
  return %0 : tensor<256xcomplex<f32>>
}
