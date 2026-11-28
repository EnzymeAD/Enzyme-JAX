// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt "--distributed-print-general-plans=mode=price holdings=0;0 dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICE
// RUN: ls %t.dir | count 2
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=MODULE
// RUN: cat %t.dir/*.mlir | FileCheck %s --check-prefix=LOCAL

// A term whose lowering communicates is priced cut at its collectives: each
// collective through its normal form, and each run of local ops between them
// as a kernel module. A srt_swap with its digit held all-gathers its input
// first, so the run before the collective is empty. After it come two modules
// (dumped in no fixed order):
// - the parity of the device's coordinate, decoded from the partition id,
//   which reads no collective result and so is a run of its own;
// - the slices, the compare-exchange and the select on that parity.
// PRICE: term 0 srt_swap cost {{[0-9.]+}}
// PRICE-NEXT: part collective
// PRICE: total
// MODULE-DAG: func.func @kernel(%[[ID:.*]]: tensor<ui32>) -> tensor<1x4xi1>
// MODULE-DAG: stablehlo.convert %[[ID]]
// MODULE-DAG: func.func @kernel(%{{.*}}: tensor<1x4x2xf32>, %[[PARITY:.*]]: tensor<1x4xi1>) -> tensor<1x4xf32>
// MODULE-DAG: stablehlo.minimum
// MODULE-DAG: stablehlo.select %[[PARITY]]
// LOCAL-NOT: distributed.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @swap_held(%a: tensor<2x4xf32>) -> tensor<2x4xf32> {
  %0 = distributed.Term "srt_swap"(%a) roles <([i, j])->([i, j]) {i=2, j=4}> : (tensor<2x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
