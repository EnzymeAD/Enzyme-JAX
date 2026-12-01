// RUN: rm -rf %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1 binding=0 events=true event-memory-factor=0 unit-plans=fixed chunk-prices=7:s1.d12x4 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: grep -l 'func.func @kernel(%arg0: tensor<2x1x1x2x2xcomplex<f32>>' %t.dir/*.mlir | count 1
// RUN: grep -l 'func.func @kernel(%arg0: tensor<2x1x1x2x2xcomplex<f32>>' %t.dir/*.mlir | xargs cat | FileCheck %s --check-prefix=MODULE

// unit_term_chunk_has_glue (fixed plan): a unit term's chunk is priced as the
// term's kernel as the manifest builds it, glue included, on the chunk mesh.
// The 64-point fft of print_lns_events_chunk_prices.mlir has a twiddle (event
// 7) whose kernel transposes its operand into the twiddle's view. Its chunk
// along s1.d12, of extent 4, holds that digit on the chunk axis: the chunk's
// module reads a tile with a 1 where the whole's has 4, transposes it as the
// whole kernel does, and applies the twiddle. The twiddle's base case has no
// transpose of its own, so the transpose is the glue.
// CHECK-LABEL: remark: chunk prices
// CHECK-NEXT: event 7 s1.d12x4: kernel K 4 query {{[0-9]+}}{{$}}
// MODULE-LABEL: func.func @kernel(
// MODULE-SAME: %[[ARG:.*]]: tensor<2x1x1x2x2xcomplex<f32>>, %{{.*}}: tensor<ui32>)
// MODULE: %[[VIEW:.*]] = stablehlo.transpose %[[ARG]]
// MODULE: stablehlo.cosine
// MODULE: stablehlo.multiply %[[VIEW]], %{{.*}} : tensor<2x1x1x2x2xcomplex<f32>>
func.func @main(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
