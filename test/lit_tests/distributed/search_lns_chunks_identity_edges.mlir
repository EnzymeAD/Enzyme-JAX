// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e10, device_mem_bandwidth = 1.0e12, axis_bandwidths = [1.0e8, 1.0e8], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=3 binding=0 rollout=true chunks=true chunks-judge=true chunks-write=true unit-plans=sparse" %s 2>/dev/null -o %t.written.mlir
// RUN: FileCheck %s --check-prefix=WRITTEN --input-file=%t.written.mlir
// RUN: enzymexlamlir-opt --split-input-file "--distributed-manifest-units=record-unit-entries=true unit-plans=sparse" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %t.written.mlir -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOWERED --implicit-check-not=error

// Identity edges between the items of a chunk run, written for a fixed plan
// and binding (distributed-print-plan-digits chunks-write) on a 2 x 2 mesh
// whose backend overlaps the chunks the program emits. An identity edge moves
// nothing, so the run's events read across it; the writer gives it an item
// at the run's digit on the tensor it reads, so that the run is connected in
// the IR and each tile is chunked at one place.

// A run along the batch through a sparse fft unit, the kernel after it and a
// second fft unit. The edges from the first unit's result take the digit's
// place on that boundary tensor, which can differ from its place on the last
// term's own view. The kernel yields its product transposed and the
// product's sine: its item names the batch on its first result, dimension 2,
// and the edge reading the sine takes dimension 0. All of them lower as one
// run.
// WRITTEN: distributed.chunk = [{{{[^}]*}}run = [[ID:[0-9]+]] : i64, stage = 0 : i64, term = 0 : i64}
// WRITTEN: distributed.Await {{.*}}{distributed.chunk = {digit = 0 : i64, dimension = 0 : i64, {{[^}]*}}run = [[ID]] : i64
// WRITTEN: distributed.Await {{.*}}{distributed.chunk = {digit = 0 : i64, dimension = 0 : i64, {{[^}]*}}run = [[ID]] : i64
// WRITTEN: %[[KERNEL:.*]]:2 = distributed.DistributedKernel
// WRITTEN: } {distributed.chunk = {digit = 0 : i64, dimension = 2 : i64, {{[^}]*}}run = [[ID]] : i64
// WRITTEN-NEXT: %[[RESULT:.*]] = distributed.AnchorPartitioning %[[KERNEL]]#1
// WRITTEN-NEXT: %[[EDGE:.*]] = distributed.Collective %[[RESULT]]
// WRITTEN-NEXT: distributed.Await %[[EDGE]] {distributed.chunk = {digit = 0 : i64, dimension = 0 : i64, {{[^}]*}}run = [[ID]] : i64
// WRITTEN: distributed.chunk = [{digit = 0 : i64, dimension = 0 : i64, {{[^}]*}}run = [[ID]] : i64, stage = 1 : i64, term = 0 : i64}]
// LOWERED: (S) {{[1-9][0-9]*}} chunk-items-checked
func.func @main(%a: tensor<2x128x128xcomplex<f32>>) -> (tensor<128x128x2xcomplex<f32>>, tensor<2x128x128xcomplex<f32>>) {
  %0 = stablehlo.fft %a, type = FFT, length = [128, 128] : (tensor<2x128x128xcomplex<f32>>) -> tensor<2x128x128xcomplex<f32>>
  %1 = stablehlo.multiply %0, %0 : tensor<2x128x128xcomplex<f32>>
  %2 = stablehlo.transpose %1, dims = [1, 2, 0] : (tensor<2x128x128xcomplex<f32>>) -> tensor<128x128x2xcomplex<f32>>
  %3 = stablehlo.sine %1 : tensor<2x128x128xcomplex<f32>>
  %4 = stablehlo.fft %3, type = FFT, length = [128, 128] : (tensor<2x128x128xcomplex<f32>>) -> tensor<2x128x128xcomplex<f32>>
  return %2, %4 : tensor<128x128x2xcomplex<f32>>, tensor<2x128x128xcomplex<f32>>
}

// -----

// A run that ends at the unit's result: the kernel reading it names the batch
// whole, a digit the run's does not continue. The identity edges between
// them lead out of the run, so they take no item, and the unit's result
// leaves the run through a join.
// WRITTEN: distributed.chunk = [{{{[^}]*}}run = [[ID:[0-9]+]] : i64, stage = 0 : i64, term = 0 : i64}
// WRITTEN-NOT: distributed.chunk
// WRITTEN: distributed.Await
// WRITTEN-NOT: distributed.chunk
// WRITTEN: distributed.Await
// WRITTEN-NOT: distributed.chunk
// WRITTEN: distributed.CastLocalToGlobal
// LOWERED: (S) {{[1-9][0-9]*}} chunk-items-checked
func.func @main(%a: tensor<64x32x32xcomplex<f32>>) -> tensor<64x32x32xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [32, 32] : (tensor<64x32x32xcomplex<f32>>) -> tensor<64x32x32xcomplex<f32>>
  %1 = stablehlo.multiply %0, %0 : tensor<64x32x32xcomplex<f32>>
  return %1 : tensor<64x32x32xcomplex<f32>>
}
