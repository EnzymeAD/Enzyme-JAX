// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e10, device_mem_bandwidth = 1.0e12, axis_bandwidths = [1.0e8, 1.0e8], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=3 binding=0 rollout=true chunks=true chunks-judge=true chunks-write=true unit-plans=sparse" %s 2>/dev/null -o %t.written.mlir
// RUN: FileCheck %s --check-prefix=WRITTEN --input-file=%t.written.mlir
// RUN: enzymexlamlir-opt --distributed-manifest-units=unit-plans=sparse %t.written.mlir 2>/dev/null | FileCheck %s --check-prefix=MANIFESTED
// RUN: enzymexlamlir-opt "--distributed-manifest-units=record-unit-entries=true unit-plans=sparse" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %t.written.mlir -o %t.lowered.mlir 2>&1 | FileCheck %s --check-prefix=LOWERED --implicit-check-not=error
// RUN: FileCheck %s --check-prefix=NOCHUNK --input-file=%t.lowered.mlir --implicit-check-not=distributed.chunk
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e10, device_mem_bandwidth = 1.0e12, axis_bandwidths = [1.0e8, 1.0e8], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=search search-rollouts=4 unit-plans=sparse" "--distributed-manifest-units=record-unit-entries=true unit-plans=sparse" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEARCHED --implicit-check-not=error

// Chunk runs inside a derivation unit priced and manifested from its sparse
// segment plan, written and lowered. The unit is a 2-D fft of 32 x 32 over a
// batch of 64 on a 2 x 2 mesh whose links move 100 bytes per microsecond and
// whose backend overlaps the chunks the program emits. Under plan 3 the
// unit's sparse plan is a dft term, an all-gather handing off to the second
// segment, and a dft term; the all-gather stalls the second dft, and the
// batch is an elementwise axis every term carries.

// A fixed plan and binding (distributed-print-plan-digits chunks-write),
// whose estimate keeps a run along the batch through the handoff: the unit
// lists one item per term, by the term's index in the manifested unit (its
// entry's index less the input ends), all of one run.
// WRITTEN: distributed.chunk = [{{{[^}]*}}position = 0 : i64, run = [[ID:[0-9]+]] : i64, stage = 0 : i64, term = 0 : i64}, {{{[^}]*}}position = 1 : i64, run = [[ID]] : i64, stage = 0 : i64, term = 1 : i64}, {{{[^}]*}}position = 0 : i64, run = [[ID]] : i64, stage = 1 : i64, term = 2 : i64}]

// distributed-manifest-units re-plans the unit from its placement and passes
// each item to what its term becomes: the first dft's term kernel, the
// handoff's Await and the second dft's term kernel, which yields the batch
// as dimension 0 of the contract's output view.
// MANIFESTED: } {distributed.chunk = {{{[^}]*}}position = 0 : i64, run = [[ID:[0-9]+]] : i64, stage = 0 : i64}, distributed.derivation_term = array<i64: 0, 0>}
// MANIFESTED: distributed.Await {{.*}}{distributed.chunk = {{{[^}]*}}position = 1 : i64, run = [[ID]] : i64, stage = 0 : i64}, distributed.derivation_term = array<i64: 0, 1>}
// MANIFESTED: } {distributed.chunk = {{{[^}]*}}dimension = 0 : i64, {{[^}]*}}run = [[ID]] : i64, stage = 1 : i64}, distributed.derivation_term = array<i64: 0, 2>}

// The written run lowers: per-device lowering expands every item, finds each
// copy as its sub-events and the unit's terms as priced (check-lowered-units,
// with the unit's entry kept by the manifest), and leaves no chunk attribute.
// LOWERED: (S) {{[1-9][0-9]*}} chunk-items-checked
// LOWERED: (S) {{[1-9][0-9]*}} terms-checked
// NOCHUNK: distributed.DistributedKernel

// The search under sparse unit plans completes, and its output manifests and
// lowers without error, with the unit's terms checked against their priced
// plan. Its winner need not have runs, so this checks no chunk count.
// SEARCHED: (S) {{[1-9][0-9]*}} terms-checked

// A batched 2-D fft whose sparse plan hands off between its two dfts.
func.func @main(%a: tensor<64x32x32xcomplex<f32>>) -> tensor<64x32x32xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [32, 32] : (tensor<64x32x32xcomplex<f32>>) -> tensor<64x32x32xcomplex<f32>>
  return %0 : tensor<64x32x32xcomplex<f32>>
}
