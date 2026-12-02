// The lowering of a plan search's winner when a unit's derivation is a graph
// of terms. The input is an affine scan of 64 rows between a negate and an
// exponential, written as a distributed.Term since no StableHLO op derives to
// a scan, on a 2x2 mesh whose devices compute slowly beside fast links, so
// that holding the scanned dimension can pay (the scan's block rule: a scan
// of each block, the totals gathered and scanned, and a combine of two
// operands). No plan, price or winner is pinned, so a unit lowered as a graph
// is covered only while the search picks one.

// lower: the winner lowers with no unit, term, kernel or abstract collective
// left, its unit's plan read from the search's entry. check-lowered-units
// compares each of its term kernels with the search's entry, and check-order
// finds the kernels and collectives in the order the search wrote.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e11, 1.0e11], axis_latencies = [1.0e-7, 1.0e-7], device_flops = 1.0e6, device_mem_bandwidth = 1.0e7}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="unit-plans=sparse check-unit-prices=true search-rollouts=40 tag-order=true" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline="unit-plans=sparse check-lowered-units=true check-order=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %s 2>%t.lower.stats | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=LOWER_STATS --implicit-check-not=error < %t.lower.stats
// LOWER: sym_name = "main"
// LOWER_STATS: remark: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared with their priced plan
// LOWER_STATS: remark: check-order: {{[1-9][0-9]*}} tagged ops in order
// LOWER_STATS: ManifestUnitsPass
// LOWER_STATS-NEXT: (S) 1 units-cached
// LOWER_STATS-NEXT: (S) 0 units-solved
// LOWER_STATS: PerDeviceLoweringPass
// LOWER_STATS: (S) {{[1-9][0-9]*}} terms-checked
// LOWER_STATS-NEXT: (S) 0 units-skipped

func.func @main(%a: tensor<64x2xf32>) -> tensor<64x2xf32> {
  %0 = stablehlo.negate %a : tensor<64x2xf32>
  %1 = distributed.Term "scan"(%0) roles <([i, j])->([i, j]) {i=64, j=2}> params {monoid = "affine"} : (tensor<64x2xf32>) -> tensor<64x2xf32>
  %2 = stablehlo.exponential %1 : tensor<64x2xf32>
  return %2 : tensor<64x2xf32>
}
