// The lowering of a plan search's winner under unit-plans=guide: ManifestUnits
// reads each unit's plan through the solve-mode query, so after a search in
// the same context it reads the finishing phase's entry, and it solves the
// unit again when the key differs. The input is search_lns_guide.mlir's
// batched 8-point fft on a 2x2 mesh whose two axes have different links.

// lower: the winner lowers with no unit, term, kernel or abstract collective
// left, and its one unit's plan comes from the finishing phase's entry, after
// the cse, canonicalize and stabilize-axis-order the numerics harness runs
// between the search and the lowering. check-lowered-units finds the guide
// unit's entry, which records each run as local kernels without pieces, so
// each of its terms is compared by its collectives alone.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=40" --cse --canonicalize --stabilize-axis-order --distributed-search-lowering-pipeline="unit-plans=guide check-lowered-units=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %s 2>%t.lower.stats | FileCheck %s --check-prefix=LOWER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=LOWER_STATS < %t.lower.stats
// LOWER: sym_name = "main"
// LOWER: stablehlo.fft
// LOWER_STATS: remark: check-lowered-units: unit {{[0-9]+}}: {{[1-9][0-9]*}} terms compared with their priced plan, by their collectives alone
// LOWER_STATS: ManifestUnitsPass
// LOWER_STATS-NEXT: (S) 1 units-cached
// LOWER_STATS-NEXT: (S) 0 units-solved
// LOWER_STATS: PerDeviceLoweringPass
// LOWER_STATS-NEXT: (S) {{[0-9]+}} chunk-items-checked
// LOWER_STATS-NEXT: (S) {{[0-9]+}} glue-transposes
// LOWER_STATS-NEXT: (S) {{[0-9]+}} lowered-term-transposes
// LOWER_STATS-NEXT: (S) {{[0-9]+}} priced-term-transposes
// LOWER_STATS-NEXT: (S) {{[1-9][0-9]*}} terms-checked
// LOWER_STATS-NEXT: (S) {{[1-9][0-9]*}} terms-collectives-only
// LOWER_STATS-NEXT: (S) 0 units-skipped

// mismatch: a search whose finishing phase solved at level 2, lowered at the
// default level 1, finds no entry under its key and solves the unit again.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide finish-level=2 search-rollouts=40" --distributed-search-lowering-pipeline="unit-plans=guide" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MISMATCH
// MISMATCH: ManifestUnitsPass
// MISMATCH-NEXT: (S) 0 units-cached
// MISMATCH-NEXT: (S) 1 units-solved

// dump: the search's lowering of its best candidate (dump-best) solves the
// units at the search's finish-level, so it reads the finishing phase's
// level-2 entry and adds no level-1 one.
// RUN: rm -rf %t.dump && mkdir -p %t.dump
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.dump module-name=dump" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide finish-level=2 search-rollouts=40 dump-best=true" --distributed-print-kernel-costs="unit-plans=guide" --distributed-print-kernel-costs="unit-plans=guide finish-level=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DUMP
// DUMP-NOT: error
// DUMP: // Best search candidate (ok
// DUMP-NOT: error
// DUMP: plan guide level 1 {{[0-9:,;.-]+}}{{$}}
// DUMP-NOT: error
// DUMP: plan guide level 2 {{[0-9:,;.-]+}} cached
// DUMP-NOT: error

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
