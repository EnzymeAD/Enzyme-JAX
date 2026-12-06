// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-print-plan-digits="plan=1 binding=0 rollout=true chunks=true chunks-judge=true chunks-write=true unit-plans=fixed" %s 2>/dev/null -o %t.written.mlir
// RUN: FileCheck %s --check-prefix=WRITTEN --input-file=%t.written.mlir
// RUN: enzymexlamlir-opt --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %t.written.mlir -o %t.lowered.mlir 2>&1 | FileCheck %s --check-prefix=LOWERED --implicit-check-not=error
// RUN: FileCheck %s --check-prefix=NOCHUNK --input-file=%t.lowered.mlir --implicit-check-not=distributed.chunk
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=search search-rollouts=40 unit-plans=fixed" --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEARCHED --implicit-check-not=error
// RUN: rm -rf %t.list
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.list module-name=listorder" --distributed-search-strategies="chunks=search rollout-order=list search-rollouts=40 unit-plans=fixed" --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SEARCHED --implicit-check-not=error
// RUN: cat %t.list/listorder-*/Main/info.json | FileCheck %s --check-prefix=LISTORDER
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-rollouts=40 unit-plans=fixed" %s -o %t.default.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=search search-rollouts=40 unit-plans=fixed" %s -o %t.search.mlir
// RUN: diff %t.default.mlir %t.search.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"none\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="search-rollouts=40 unit-plans=fixed" %s -o %t.none.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"none\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=off search-rollouts=40 unit-plans=fixed" %s -o %t.none_off.mlir
// RUN: diff %t.none.mlir %t.none_off.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"backend\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=search search-rollouts=40 unit-plans=fixed" %s -o %t.backend.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"backend\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=off search-rollouts=40 unit-plans=fixed" %s -o %t.backend_off.mlir
// RUN: diff %t.backend.mlir %t.backend_off.mlir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=winner search-rollouts=40 unit-plans=fixed" %s -o /dev/null
// RUN: rm -rf %t.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.logs module-name=chunkcheck" --distributed-search-strategies="chunks=search chunk-estimate=check search-rollouts=40 unit-plans=fixed" %s -o /dev/null
// RUN: cat %t.logs/chunkcheck-*/Main/info.json | FileCheck %s --check-prefix=CHECKMODE
// RUN: rm -rf %t.refine
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.refine module-name=refine" --distributed-search-strategies="chunks=search chunk-refine=credited search-rollouts=40 unit-plans=fixed" --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CREDITED --implicit-check-not=error
// RUN: cat %t.refine/refine-*/Main/info.json | FileCheck %s --check-prefix=REFINE
// RUN: rm -rf %t.check
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh2 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.check module-name=check" --distributed-search-strategies="chunks=search chunk-refine=check search-rollouts=40 unit-plans=fixed" --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CREDITED --implicit-check-not=error
// RUN: cat %t.check/check-*/Main/info.json | FileCheck %s --check-prefix=CHECKREFINE
// RUN: cat %t.check/check-*/Candidates/1/info.json | FileCheck %s --check-prefix=CHECKCANDIDATE
// RUN: cat %t.refine/refine-*/Main/info.json %t.check/check-*/Main/info.json | FileCheck %s --check-prefix=SAMEPATH

// Chunk runs written and lowered, on one mesh axis of 2 devices whose links
// move 10 bytes per microsecond and whose backend overlaps the chunks the
// program emits. The program needs an edge: the second dot reads every row
// of the first's result, so a plan that splits the rows moves them, and the
// work beside the edge can hide it.

// A fixed plan and binding (distributed-print-plan-digits chunks-write),
// whose estimate keeps a run through the edge: the first dot and the two
// collectives between the dots in stage 0, the second dot in stage 1, all of
// one run. One of the collectives is an identity edge, which has no event;
// it is written so that the run is connected in the IR.
// WRITTEN: } {distributed.chunk = {digit = {{[0-9]+}} : i64, dimension = {{[0-9]+}} : i64, extents = array<i64: 2{{(, 2)?(, 2)?}}>, position = 0 : i64, run = [[ID:[0-9]+]] : i64, stage = 0 : i64}}
// WRITTEN: distributed.Await {{.*}}{distributed.chunk = {{{.*}}run = [[ID]] : i64, stage = 0 : i64}}
// WRITTEN: distributed.Await {{.*}}{distributed.chunk = {{{.*}}run = [[ID]] : i64, stage = 0 : i64}}
// WRITTEN: } {distributed.chunk = {{{.*}}position = 0 : i64, run = [[ID]] : i64, stage = 1 : i64}}

// The written runs lower: per-device lowering expands every item, finds each
// copy as its sub-events (check-lowered-units), and leaves no chunk
// attribute.
// LOWERED: (S) {{[1-9][0-9]*}} chunk-items-checked
// NOCHUNK: distributed.DistributedKernel

// The search's winner, with whatever runs it has, lowers the same way.
// SEARCHED: chunk-items-checked

// Under rollout-order=list the winner's runs are planned on list order, so
// they are written as their items stand and its schedule's order is not
// written; they still lower.
// LISTORDER: "winner_schedule":{{{.*}}"written":false}

// The default is chunks=search. Under overlap=none nothing is chunked, and
// under overlap=backend, whose program emits no chunk, nothing is written:
// both outputs equal chunks=off's (the diffs above). chunks=winner completes.

// chunk-estimate=check judges every estimate and logs its gaps.
// CHECKMODE: "check":{"first_round":[{{.*}}],"judged":[{{.*}}]}

// chunk-refine=credited completes and its answer lowers, and its refine log
// counts every plan credited as estimated or skipped. Which plans are
// skipped is not checked.
// CREDITED: chunk-items-checked
// REFINE: "refine":{"mode":"credited","plans":[[#PLANS:]],"skipped":[[#SKIPPED:]],
// REFINE-SAME: "triggered":[[#PLANS-SKIPPED]]}

// chunk-refine=check takes credited's path but estimates every plan, and
// logs what crediting saw: the gap quantiles are numbers, every plan
// credited was triggered or skipped, the rankings name a plan, and each
// candidate gives its credited time.
// CHECKREFINE: "credit":{"answer_time":{{[0-9.e+-]+}},"best_skipped_estimate":{{[0-9.e+-]+|null}},
// CHECKREFINE-SAME: "gap":{"estimate_below_credited":{{[0-9]+}},"max":{{[0-9.e+-]+}},"median":{{[0-9.e+-]+}},"p95":{{[0-9.e+-]+}},"plans":{{[1-9][0-9]*}}},
// CHECKREFINE-SAME: "gap_capped":{"max":{{[0-9.e+-]+|null}},"median":{{[0-9.e+-]+|null}},"p95":{{[0-9.e+-]+|null}},"plans":{{[0-9]+}}},
// CHECKREFINE-SAME: "gap_uncapped":{"max":{{[0-9.e+-]+|null}},"median":{{[0-9.e+-]+|null}},"p95":{{[0-9.e+-]+|null}},"plans":{{[0-9]+}}},
// CHECKREFINE-SAME: "lead_loss":{"held":{"chains":{{[0-9]+}},"seconds":{{[0-9.e+-]+}}},"reader_cap":{"readers":{{[0-9]+}},"seconds":{{[0-9.e+-]+}}}},
// CHECKREFINE-SAME: "rankings":{"credited":{"time":{{[0-9.e+-]+}},"uid":{{[0-9]+}}},"estimated":{"time":{{[0-9.e+-]+}},"uid":{{[0-9]+}}},"mixed":{"time":{{[0-9.e+-]+}},"uid":{{[0-9]+}}}},
// CHECKREFINE-SAME: "skipped_better":{"largest_gap":{{[0-9.e+-]+}},"plans":{{[0-9]+}},"summed_gap":{{[0-9.e+-]+}}}
// CHECKREFINE: "refine":{"mode":"check","plans":[[#CHECKPLANS:]],"skipped":[[#CHECKSKIPPED:]],
// CHECKREFINE-SAME: "triggered":[[#CHECKPLANS-CHECKSKIPPED]]}
// CHECKREFINE: "cpu_seconds":{{.*}}"chunks":{"carries":{{[0-9.e+-]+}},"check":{{[0-9.e+-]+}}
// Check mode takes credited mode's path: on the same input both credit,
// estimate and skip the same numbers of plans.
// SAMEPATH: "refine":{"mode":"credited","plans":[[#SAMEPLANS:]],"skipped":[[#SAMESKIPPED:]],"triggered":[[#SAMETRIGGERED:]]}
// SAMEPATH: "refine":{"mode":"check","plans":[[#SAMEPLANS]],"skipped":[[#SAMESKIPPED]],"triggered":[[#SAMETRIGGERED]]}
// CHECKCANDIDATE: "credited_time":{{[0-9.e+-]+}}
// CHECKCANDIDATE: "refined":{{true|false}}
func.func @main(%x: tensor<256x512xf32>, %w: tensor<512x64xf32>) -> tensor<256x256xf32> {
  %a = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<256x512xf32>, tensor<512x64xf32>) -> tensor<256x64xf32>
  %s = stablehlo.dot_general %a, %a, contracting_dims = [1] x [1] : (tensor<256x64xf32>, tensor<256x64xf32>) -> tensor<256x256xf32>
  return %s : tensor<256x256xf32>
}
