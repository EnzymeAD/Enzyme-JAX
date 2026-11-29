// The lowering of a plan search's winner under unit-plans=sparse: the search
// keeps its answer's unit plans in the cost cache under each unit's
// solve-mode key, so distributed-manifest-units in the same context lowers
// the plans the search priced, and derives a first answer of its own when the
// key differs or the search ran in another process. The input is search_lns_guide.mlir's
// batched 8-point fft on a 2x2 mesh whose two axes have different links. No
// plan, price or winner is pinned.

// lower: the winner lowers with no unit, term, kernel or abstract collective
// left, its one unit's plan read from the search's entry after the cse,
// canonicalize and stabilize-axis-order the numerics harness runs between the
// search and the lowering. check-lowered-units compares each of its term
// kernels with the search's entry, with the pieces the manifest prices its
// plan with.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse check-unit-prices=true search-rollouts=40" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline="unit-plans=sparse check-lowered-units=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %s 2>%t.lower.stats | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=LOWER_STATS --implicit-check-not=error < %t.lower.stats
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

// mismatch: a search at two budget doublings, lowered at the default one,
// finds no entry under its key, says so, and derives the unit again. The
// search's lowering of its best candidate (dump-best) lowers the units from
// the plans it kept.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse unit-budget-doublings=2 search-rollouts=40 dump-best=true" --distributed-search-lowering-pipeline="unit-plans=sparse" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MISMATCH --implicit-check-not=error
// MISMATCH: // Best search candidate (ok
// MISMATCH: remark: distributed-manifest-units: a plan search in this context kept {{[1-9][0-9]*}} unit plans, but none under this unit's key, so it lowers a first answer
// MISMATCH: ManifestUnitsPass
// MISMATCH-NEXT: (S) 0 units-cached
// MISMATCH-NEXT: (S) 1 units-solved

// separate: a lowering in another process than the search finds nothing
// cached and lowers the unit's first answer, which still lowers completely
// and passes check-lowered-units.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=40" %s -o %t.searched.mlir
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-search-lowering-pipeline="unit-plans=sparse check-lowered-units=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %t.searched.mlir 2>%t.separate.stats | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=SEPARATE --implicit-check-not=error < %t.separate.stats
// SEPARATE: remark: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared with their priced plan
// SEPARATE: ManifestUnitsPass
// SEPARATE-NEXT: (S) 0 units-cached
// SEPARATE-NEXT: (S) 1 units-solved

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
