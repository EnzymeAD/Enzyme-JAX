// The lowering of a plan search's winner under unit-plans=sparse, on an input
// whose winning unit plan is likely to distribute its operator: a 16x16 2-D
// fft on a 2x2 mesh whose links are far faster than its devices, so a plan
// that spreads the transform over the mesh inside the unit is cheap. The
// search keeps its answer under the unit's key, distributed-manifest-units in
// the same context lowers it, and check-lowered-units compares each of its
// term kernels with the search's entry. No plan, price or winner is pinned,
// so the checks hold for a local winner too.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e14, 1.0e14], axis_latencies = [1.0e-9, 1.0e-9], launch_latency = 1.0e-9, device_flops = 1.0e6, device_mem_bandwidth = 1.0e6}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse check-unit-prices=true search-rollouts=40" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline="unit-plans=sparse check-lowered-units=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %s 2>%t.stats | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=LOWER_STATS --implicit-check-not=error < %t.stats
// LOWER: sym_name = "main"
// LOWER: stablehlo.fft
// LOWER_STATS: remark: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared with their priced plan
// LOWER_STATS: ManifestUnitsPass
// LOWER_STATS-NEXT: (S) 1 units-cached
// LOWER_STATS-NEXT: (S) 0 units-solved
// LOWER_STATS: PerDeviceLoweringPass
// LOWER_STATS-NEXT: (S) {{[0-9]+}} chunk-items-checked
// LOWER_STATS-NEXT: (S) {{[0-9]+}} glue-transposes
// LOWER_STATS-NEXT: (S) {{[0-9]+}} lowered-term-transposes
// LOWER_STATS-NEXT: (S) {{[0-9]+}} priced-term-transposes
// LOWER_STATS-NEXT: (S) {{[1-9][0-9]*}} terms-checked
// LOWER_STATS-NEXT: (S) 0 terms-collectives-only
// LOWER_STATS-NEXT: (S) 0 units-skipped

func.func @main(%a: tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16, 16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
  return %0 : tensor<16x16xcomplex<f32>>
}
