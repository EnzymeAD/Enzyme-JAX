// A pricing fault, a debug check finding that two prices of one thing differ,
// fails the search outright even with fail-on-bad-candidate off: it is never
// a bad candidate or a cached unit rejection. Each case forces one check to
// disagree with the debug-only force-pricing-fault option, optionally only
// while one part of the search prices.

// sparse_atom_key_median: under unit-plans=sparse, an atom-key=check
// difference in a deriver's ledger, met at the median link (the start
// bindings' assignments).
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false atom-key=check force-pricing-fault=atom-key@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ATOM_KEY_MEDIAN
// SPARSE_ATOM_KEY_MEDIAN: error: distributed-search-strategies: the pricing is at fault (noticed after a start binding's assignment): atom key check:
// SPARSE_ATOM_KEY_MEDIAN-NOT: no viable candidate

// sparse_atom_key_main: the same, met at the mesh's own links (a candidate's
// parts).
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false atom-key=check force-pricing-fault=atom-key@candidate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ATOM_KEY_MAIN
// SPARSE_ATOM_KEY_MAIN: error: distributed-search-strategies: the pricing is at fault (noticed after pricing a candidate's parts): atom key check:
// SPARSE_ATOM_KEY_MAIN-NOT: no viable candidate

// sparse_reprice_median: a unit's archived plan whose re-price disagrees with
// its archived price, met at the median link.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=sparse-reprice@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_REPRICE_MEDIAN
// SPARSE_REPRICE_MEDIAN: error: distributed-search-strategies: the pricing is at fault (noticed after a start binding's assignment): the unit's sparse plan {{.*}} term by term
// SPARSE_REPRICE_MEDIAN-NOT: no viable candidate

// sparse_reprice_main: the same, met at the mesh's own links.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=sparse-reprice@candidate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_REPRICE_MAIN
// SPARSE_REPRICE_MAIN: error: distributed-search-strategies: the pricing is at fault (noticed after pricing a candidate's parts): the unit's sparse plan {{.*}} term by term
// SPARSE_REPRICE_MAIN-NOT: no viable candidate

module {
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
}
