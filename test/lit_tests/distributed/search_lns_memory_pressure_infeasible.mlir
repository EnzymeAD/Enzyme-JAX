// RUN: rm -rf %t.pressure.logs && mkdir -p %t.pressure.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --set-distributed-logging="root=%t.pressure.logs module-name=scan" --distributed-search-strategies="early-stop-min-seconds=0 unit-plans=fixed search-rollouts=100000 search-moves=300 search-seed=0 patience=3 log-progress=true memory-capacity=100000" %s -o %t.pressure.mlir 2> %t.pressure.log
// RUN: awk 1 %t.pressure.logs/scan-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"uid":([0-9]+).*/\4 \2 \3 \1/' | sort > %t.pressure.candidates
// RUN: rm -rf %t.off.logs && mkdir -p %t.off.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --set-distributed-logging="root=%t.off.logs module-name=scan" --distributed-search-strategies="early-stop-min-seconds=0 unit-plans=fixed search-rollouts=100000 search-moves=300 search-seed=0 patience=3 log-progress=true memory-capacity=100000 memory-repair=off" %s -o %t.off.mlir 2> %t.off.log
// RUN: awk 1 %t.off.logs/scan-*/Candidates/*/info.json | sed -E 's/.*"binding":(\[[^]]*\]).*"parent_uid":([^,]*),"plan":(\[.*\]),"plan_id".*"uid":([0-9]+).*/\4 \2 \3 \1/' | sort > %t.off.candidates
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.pressure.mlir > %t.pressure.module
// RUN: sed 's/distributed.logging_root = "[^"]*"//' %t.off.mlir > %t.off.module
// RUN: diff %t.pressure.module %t.off.module
// RUN: diff %t.pressure.candidates %t.off.candidates
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.pressure.log > %t.pressure.moves
// RUN: grep -o "[0-9]* restarts, [0-9]* new bests, [0-9]* accepted" %t.off.log > %t.off.moves
// RUN: diff %t.pressure.moves %t.off.moves
// RUN: FileCheck %s --check-prefix=INFEASIBLE_CURRENT --input-file=%t.pressure.log
// The band counts below need search-seed=0 to make at least one move from an
// infeasible current plan; no counter shows such a move directly. A seed that
// makes none leaves the band count equal to the moves and fails the check.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 unit-plans=fixed search-rollouts=100000 search-moves=300 search-seed=0 patience=3 log-progress=true memory-capacity=100000 memory-margin=0.9999 memory-entry=off pressure-band-share=1" %s -o /dev/null 2> %t.band.log
// RUN: FileCheck %s --check-prefix=BAND --input-file=%t.band.log
// RUN: grep -o -E "[0-9]+ moves,|pressure repairs [0-9]+|moves in band [0-9]+" %t.band.log | FileCheck %s --check-prefix=BAND_COUNTS

// pressure_infeasible_current: the pressure repair from an infeasible current
// plan, on an affine scan of 16 rows (search_lns_sparse_refused.mlir's) whose
// fixed plan (unit-plans=fixed, which the sparse deriver would price) refuses
// a unit that shards the scanned axis, so that some random restarts are
// infeasible. Every plan fits 100000 bytes, below the target, so
// a move from a feasible plan never draws the repair. A move from an
// infeasible restart must not draw it either, nor a random number: the search
// equals the memory-repair=off search, with the same module, the same plans
// evaluated in the same order from the same parents, and the same restarts,
// new bests and accepts. Some plans are infeasible, and patience=3 restarts
// often, so that some restarts are.
// INFEASIBLE_CURRENT: lns: {{.*}} {{[1-9][0-9]*}} restarts, {{.*}} {{[1-9][0-9]*}} infeasible,
// INFEASIBLE_CURRENT: pressure repairs 0, pressure relief steps 0, pressure evictions 0, pressure fit 0, pressure improved 0, pressure parent again 0, moves over 0, moves in band 0

// band_infeasible_current: the same search with every plan in the band: the
// target is under 10 bytes, below any plan's peak, and every plan fits 100000
// bytes. With pressure-band-share=1 each move from a feasible current plan
// counts in the band and draws the repair, so the two counts are equal. A
// move from an infeasible restart counts in neither, which keeps the band
// count below the moves. Entry plans are drawn as without a capacity, so some
// restarts are infeasible again.
// BAND: lns: {{.*}} {{[1-9][0-9]*}} restarts, {{.*}} {{[1-9][0-9]*}} infeasible,
// BAND: moves over 0, moves in band
// BAND_COUNTS: [[#MOVES:]] moves,
// BAND_COUNTS-NEXT: pressure repairs [[#REPAIRS:]]
// BAND_COUNTS-NEXT: moves in band [[#min(REPAIRS,MOVES-1)]]

func.func @main(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}
