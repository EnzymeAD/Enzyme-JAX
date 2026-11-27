// A pricing fault, a debug check finding that two prices of one thing differ,
// fails the search outright even with fail-on-bad-candidate off: it is never
// a bad candidate or a cached unit rejection. Each case forces one check to
// disagree with the debug-only force-pricing-fault option, optionally only
// while one part of the search prices.

// term_key: a term-key=check difference met pricing a candidate's units.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-term-key=check force-pricing-fault=term-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TERM_KEY
// TERM_KEY: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): term-key=check: the term dft
// TERM_KEY-NOT: no viable candidate

// relayout_key: a path-relayout-key=check difference met building a frontier.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RELAYOUT_KEY
// RELAYOUT_KEY: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): relayout-key=check:
// RELAYOUT_KEY-NOT: no viable candidate

// tables: a path-tables=check difference met building a frontier.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-tables=check force-pricing-fault=tables" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TABLES
// TABLES: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): table reuse check:
// TABLES-NOT: no viable candidate

// frontier_summary: a frontier member whose summary price differs from its
// solve.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=frontier-summary" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FRONTIER_SUMMARY
// FRONTIER_SUMMARY: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): the frontier member {{.*}} from its summary
// FRONTIER_SUMMARY-NOT: no viable candidate

// finish_tables: a path-tables=check difference met only by the finishing
// phase's solves, which the solve-mode query would otherwise reject and cache
// as a property of the unit.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-tables=check force-pricing-fault=tables@finish" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=FINISH_TABLES
// FINISH_TABLES: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): table reuse check:
// FINISH_TABLES-NOT: no viable candidate

// solve_summary: a finishing solve's plan whose summary price differs from
// its solve, which the solve-mode query would otherwise reject and cache.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=solve-summary" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SOLVE_SUMMARY
// SOLVE_SUMMARY: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): the unit's level 1 plan {{.*}} from its summary
// SOLVE_SUMMARY-NOT: no viable candidate

// start: a difference met only by the start bindings' assignments, whose
// median query would otherwise reject the unit and fall back to first-fit.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=START
// START: error: distributed-search-strategies: the pricing is at fault (noticed after a start binding's assignment): relayout-key=check:

// estimate: a difference met only by the gain estimates, whose charge store
// would otherwise leave the unit's estimate empty.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key@estimate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ESTIMATE
// ESTIMATE: error: distributed-search-strategies: the pricing is at fault (noticed after a gain estimate): relayout-key=check:

// two_searches: path-relayout-key=check checks in a second search of one
// pipeline, although the first search made its path pricings under the
// default modes. The first search is short, so that the second meets
// relayouts it didn't.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=1" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_RELAYOUT_KEY
// TWO_SEARCHES_RELAYOUT_KEY: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): relayout-key=check:

// two_searches_term_key: path-term-key=check compares terms in a second
// search, although the first priced the same runs and terms under the default
// modes.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-term-key=check force-pricing-fault=term-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_TERM_KEY
// TWO_SEARCHES_TERM_KEY: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): term-key=check:

// two_searches_term_key_after_off: the same after a first search under
// path-term-key=off, which priced every term at its own assignment.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 path-term-key=off" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-term-key=check force-pricing-fault=term-key" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_TERM_KEY_AFTER_OFF
// TWO_SEARCHES_TERM_KEY_AFTER_OFF: error: distributed-search-strategies: the pricing is at fault (noticed after {{.*}}): term-key=check:

// two_searches_finish_tables: path-tables=check checks the finishing solves of
// a second search, although the first solved and cached the same units.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-tables=check force-pricing-fault=tables@finish" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_FINISH_TABLES
// TWO_SEARCHES_FINISH_TABLES: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): table reuse check:

// two_searches_finish_relayout_key: path-relayout-key=check checks the
// finishing solves of a second search, as two_searches_finish_tables. Both
// searches go without gain estimates, whose charge store would otherwise meet
// the finishing solves' relayouts first, as their patterns' representatives,
// which are never compared.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 unit-estimates=none" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false path-relayout-key=check force-pricing-fault=relayout-key@finish unit-estimates=none" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_FINISH_RELAYOUT_KEY
// TWO_SEARCHES_FINISH_RELAYOUT_KEY: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): relayout-key=check:

// two_searches_solve_summary: a forced solve-summary fault reaches the
// finishing solves of a second search, which solve again rather than read the
// first's.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20" --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=solve-summary" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO_SEARCHES_SOLVE_SUMMARY
// TWO_SEARCHES_SOLVE_SUMMARY: error: distributed-search-strategies: the pricing is at fault (noticed after a finishing re-price): the unit's level 1 plan {{.*}} from its summary

// sparse_atom_key_median: under unit-plans=sparse, an atom-key=check
// difference in a deriver's ledger, met at the median link (the start
// bindings' assignments).
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false atom-key=check force-pricing-fault=atom-key@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ATOM_KEY_MEDIAN
// SPARSE_ATOM_KEY_MEDIAN: error: distributed-search-strategies: the pricing is at fault (noticed after a start binding's assignment): atom key check:
// SPARSE_ATOM_KEY_MEDIAN-NOT: no viable candidate

// sparse_atom_key_main: the same, met at the mesh's own links (a candidate's
// parts).
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false atom-key=check force-pricing-fault=atom-key@candidate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_ATOM_KEY_MAIN
// SPARSE_ATOM_KEY_MAIN: error: distributed-search-strategies: the pricing is at fault (noticed after pricing a candidate's parts): atom key check:
// SPARSE_ATOM_KEY_MAIN-NOT: no viable candidate

// sparse_reprice_median: a unit's archived plan whose re-price disagrees with
// its archived price, met at the median link.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=sparse-reprice@start" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_REPRICE_MEDIAN
// SPARSE_REPRICE_MEDIAN: error: distributed-search-strategies: the pricing is at fault (noticed after a start binding's assignment): the unit's sparse plan {{.*}} term by term
// SPARSE_REPRICE_MEDIAN-NOT: no viable candidate

// sparse_reprice_main: the same, met at the mesh's own links.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="strategy=lns unit-plans=sparse search-rollouts=20 fail-on-bad-candidate=false force-pricing-fault=sparse-reprice@candidate" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE_REPRICE_MAIN
// SPARSE_REPRICE_MAIN: error: distributed-search-strategies: the pricing is at fault (noticed after pricing a candidate's parts): the unit's sparse plan {{.*}} term by term
// SPARSE_REPRICE_MAIN-NOT: no viable candidate

module {
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
}
