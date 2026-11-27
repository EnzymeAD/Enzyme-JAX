// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=0;0 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICE
// RUN: ls %t.dir | count 1
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULE

// A term whose lowering communicates is priced cut at its collectives: each
// collective through its normal form, and each run of local ops between them
// as a kernel module. A srt_swap with its digit held all-gathers its input
// first, so the run before the collective is empty and the slices, the
// compare-exchange and the select on the device coordinate's parity, which
// decodes the partition id there, are the one module after it.
// PRICE: term 0 srt_swap cost {{[0-9.]+}}
// PRICE-NEXT: part collective
// PRICE: total
// MODULE: func.func @kernel(%[[ID:.*]]: tensor<ui32>, %{{.*}}: tensor<1x4x2xf32>)
// MODULE-NOT: distributed.
// MODULE: stablehlo.convert %[[ID]]
// MODULE: stablehlo.slice
// MODULE: stablehlo.minimum
// MODULE: stablehlo.select
// MODULE-NOT: func.func
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @swap_held(%a: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = distributed.Term "srt_swap"(%a) roles <([i, j])->([i, j]) {i=2, j=4}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
