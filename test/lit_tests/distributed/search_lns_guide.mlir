// The plan search prices derivation units from their mask frontiers under
// unit-plans=guide. The input is a batched 8-point fft on a 2x2 mesh whose
// two axes have different links (print_guide_store_pool_links.mlir's).

// guide: the search runs with every frontier price checked term by term on
// its asking unit (frontier-check) and every cached part against a fresh
// read. The part cache reads the one unit op under one contract per placement
// of its key axes, so the unit's frontier key is derived per price; keyed by
// the op alone, the check fails on the op's second contract.
// RUN: rm -rf %t.guide && mkdir -p %t.guide
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.guide module-name=guide" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20 key-counters=true" %s -o /dev/null
// RUN: sed -n 's/.*"assignment":{[^}]*"solved":\([0-9]*\)}.*"infeasible":\([0-9]*\),.*"units":{"checks":\([0-9]*\),"columns_priced":[0-9]*,"columns_reused":[0-9]*,"frontier_solves":\([0-9]*\),"frontiers":\([0-9]*\),"memo_hits":[0-9]*,"prices":\([0-9]*\),"run_keys":[0-9]*,"widened":[0-9]*}.*/\1 \2 \3 \4 \5 \6/p' %t.guide/guide-*/Main/info.json | awk '{ print "solved", ($1 > 0 ? "some" : "none"), "infeasible", $2, "checked", ($3 == $6 ? "all" : "some"), "solves", ($4 <= 3 * $5 ? "within" : "beyond"), "prices", ($6 > $4 ? "above" : "not above") }' | FileCheck %s --check-prefix=GUIDE

// prune: the guide search under path-prune=check, which fails unless every
// path solve of the stores, frontiers and finishing phase agrees pruned and
// unpruned at every state; its counters keep GUIDE's properties.
// RUN: rm -rf %t.prune && mkdir -p %t.prune
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.prune module-name=guide" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20 path-prune=check" %s -o /dev/null
// RUN: sed -n 's/.*"assignment":{[^}]*"solved":\([0-9]*\)}.*"infeasible":\([0-9]*\),.*"units":{"checks":\([0-9]*\),"columns_priced":[0-9]*,"columns_reused":[0-9]*,"frontier_solves":\([0-9]*\),"frontiers":\([0-9]*\),"memo_hits":[0-9]*,"prices":\([0-9]*\),"run_keys":[0-9]*,"widened":[0-9]*}.*/\1 \2 \3 \4 \5 \6/p' %t.prune/guide-*/Main/info.json | awk '{ print "solved", ($1 > 0 ? "some" : "none"), "infeasible", $2, "checked", ($3 == $6 ? "all" : "some"), "solves", ($4 <= 3 * $5 ? "within" : "beyond"), "prices", ($6 > $4 ? "above" : "not above") }' | FileCheck %s --check-prefix=GUIDE

// relayout: the guide search under path-relayout-key=check. It fails unless
// every relayout its path solves price through a pattern prices and plans
// alike through its own tensors; its counters keep GUIDE's properties.
// RUN: rm -rf %t.relayout && mkdir -p %t.relayout
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.relayout module-name=guide" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20 path-relayout-key=check" %s -o /dev/null
// RUN: sed -n 's/.*"assignment":{[^}]*"solved":\([0-9]*\)}.*"infeasible":\([0-9]*\),.*"units":{"checks":\([0-9]*\),"columns_priced":[0-9]*,"columns_reused":[0-9]*,"frontier_solves":\([0-9]*\),"frontiers":\([0-9]*\),"memo_hits":[0-9]*,"prices":\([0-9]*\),"run_keys":[0-9]*,"widened":[0-9]*}.*/\1 \2 \3 \4 \5 \6/p' %t.relayout/guide-*/Main/info.json | awk '{ print "solved", ($1 > 0 ? "some" : "none"), "infeasible", $2, "checked", ($3 == $6 ? "all" : "some"), "solves", ($4 <= 3 * $5 ? "within" : "beyond"), "prices", ($6 > $4 ? "above" : "not above") }' | FileCheck %s --check-prefix=GUIDE

// term: the guide search under path-term-key=check. It fails unless every
// term its run prices take from another assignment with the same canonical
// key prices alike at its own assignment; its counters keep GUIDE's
// properties.
// RUN: rm -rf %t.term && mkdir -p %t.term
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.term module-name=guide" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20 path-term-key=check" %s -o /dev/null
// RUN: sed -n 's/.*"assignment":{[^}]*"solved":\([0-9]*\)}.*"infeasible":\([0-9]*\),.*"units":{"checks":\([0-9]*\),"columns_priced":[0-9]*,"columns_reused":[0-9]*,"frontier_solves":\([0-9]*\),"frontiers":\([0-9]*\),"memo_hits":[0-9]*,"prices":\([0-9]*\),"run_keys":[0-9]*,"widened":[0-9]*}.*/\1 \2 \3 \4 \5 \6/p' %t.term/guide-*/Main/info.json | awk '{ print "solved", ($1 > 0 ? "some" : "none"), "infeasible", $2, "checked", ($3 == $6 ? "all" : "some"), "solves", ($4 <= 3 * $5 ? "within" : "beyond"), "prices", ($6 > $4 ? "above" : "not above") }' | FileCheck %s --check-prefix=GUIDE

// tables: the guide search under path-tables=check. It fails unless every
// run table and every ranked run of its path solves and guide stores prices
// alike from the shared run columns and on the unit's own probes; its
// counters keep GUIDE's properties.
// RUN: rm -rf %t.tables && mkdir -p %t.tables
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.tables module-name=guide" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide frontier-check=true part-cache=check search-rollouts=20 path-tables=check" %s -o /dev/null
// RUN: sed -n 's/.*"assignment":{[^}]*"solved":\([0-9]*\)}.*"infeasible":\([0-9]*\),.*"units":{"checks":\([0-9]*\),"columns_priced":[0-9]*,"columns_reused":[0-9]*,"frontier_solves":\([0-9]*\),"frontiers":\([0-9]*\),"memo_hits":[0-9]*,"prices":\([0-9]*\),"run_keys":[0-9]*,"widened":[0-9]*}.*/\1 \2 \3 \4 \5 \6/p' %t.tables/guide-*/Main/info.json | awk '{ print "solved", ($1 > 0 ? "some" : "none"), "infeasible", $2, "checked", ($3 == $6 ? "all" : "some"), "solves", ($4 <= 3 * $5 ? "within" : "beyond"), "prices", ($6 > $4 ? "above" : "not above") }' | FileCheck %s --check-prefix=GUIDE

// Every price was checked; frontier builds did every solve, at most the
// median link and frontier-samples' two draws each, so the assignment's median
// reads built nothing extra; prices outnumber solves, so most came from
// summaries; every unit has a plan within its budget, floored at what it is
// handed and widened where its frontier is empty, so no plan is infeasible;
// and the assignment solved start bindings from median reads.
// GUIDE: solved some infeasible 0 checked all solves within prices above

// charges: the guide run's repairs read the unit from the charge store
// (unit-estimates=charges by default), and under part-cache=check every memo
// hit was read again and agreed, or the search would have failed. The store
// built witnesses and read units, and the memo answered some reads.
// RUN: cat %t.guide/guide-*/Main/info.json | FileCheck %s --check-prefix=CHARGES
// CHARGES: "charges":{"base_cases":{{[0-9]+}},"memo_entries":{{[1-9][0-9]*}},"memo_hits":{{[1-9][0-9]*}},"readings":{{[1-9][0-9]*}},"reads":{{[1-9][0-9]*}},"solves":{{[1-9][0-9]*}},"unreadable":{{[0-9]+}},"witnesses":{{[1-9][0-9]*}}}
// CHARGES-SAME: "cpu_seconds":{{.*}}"charges":{{[0-9.e-]+}}

// The guide's counters and build times are in Main/info.json.
// RUN: cat %t.guide/guide-*/Main/info.json | FileCheck %s --check-prefix=GUIDE_INFO
// GUIDE_INFO: "cpu_seconds":{{.*}}"units":{"frontiers":{{[0-9.e-]+}},"stores":{{[0-9.e-]+}}}
// GUIDE_INFO-SAME: "units":{"checks":{{[0-9]+}},"columns_priced":{{[1-9][0-9]*}},"columns_reused":{{[0-9]+}},"frontier_solves":{{[0-9]+}},"frontiers":{{[1-9][0-9]*}},"memo_hits":{{[0-9]+}},"prices":{{[1-9][0-9]*}},"run_keys":{{[1-9][0-9]*}},"widened":{{[0-9]+}}}

// keys: under key-counters the canonical keys met at the dense path's misses
// are counted, each set non-empty and no larger than the misses it was
// counted at, and no two relayout misses of one canonical key priced
// differently. On this mesh, which numbers its devices densely, a term miss
// takes its canonical key's price under the default path-term-key=on, so its
// conflicts are 0 by construction; the term RUN above checks term keys
// instead.
// RUN: grep -ho '"keys":{[^}]*}' %t.guide/guide-*/Main/info.json | awk -F'[{},:]' '{ for (i = 3; i < NF; i += 2) { gsub(/"/, "", $i); v[$i] = $(i + 1) } print "masks", (v["mask_keys"] > 0 && v["mask_keys"] <= v["frontier_keys"] ? "within" : "beyond"), "relayouts", (v["relayout_forms"] > 0 && v["relayout_forms"] <= v["relayout_atoms"] && v["relayout_atoms"] <= v["relayout_patterns"] && v["relayout_same_axis_patterns"] <= v["relayout_patterns"] ? "within" : "beyond"), "terms", (v["term_signatures"] > 0 && v["term_signatures"] <= v["terms"] && v["term_latencies"] <= v["terms"] && v["kernel_texts"] > 0 ? "within" : "beyond"), "conflicts", v["term_conflicts"] + v["relayout_conflicts"] }' | FileCheck %s --check-prefix=KEYS
// KEYS: masks within relayouts within terms within conflicts 0{{$}}

// finish: the finishing phase re-prices at least the winner with every unit
// solved at the plan's own links, and lists the winner's one unit as solved
// at level 1. Under frontier-check each solved plan was also priced term by
// term, so the run's success says every solve agreed with its re-price.
// RUN: cat %t.guide/guide-*/Main/info.json | FileCheck %s --check-prefix=FINISH
// FINISH: "cpu_seconds":{{.*}}"finishing":{{[0-9.e-]+}}
// FINISH-SAME: "finishing":{"finish_time":{{[0-9.e+-]+}},"plans":{{[1-9][0-9]*}},"repriced":[{"finish_time":{{[0-9.e+-]+}},"search_time":{{[0-9.e+-]+}},"uid":{{[0-9]+}}}{{.*}}],"rollouts":{{[1-9][0-9]*}},"search_time":{{[0-9.e+-]+}},"skipped":0,"solves":{{[1-9][0-9]*}},"widened":{{[0-9]+}}}
// FINISH-SAME: "winner_units":[{"cost":{{[0-9.e+-]+}},"level":1,"location":"{{.*}}","plan":"{{[^"]+}}"}]

// finish_zero: with no rollouts held back the finishing phase re-prices the
// best plan alone, and finish-level=2 solves the winner's unit at level 2.
// It runs without unit estimates (no_charges below).
// handoff: the winner's applied IR finds the unit's solved plan in the unit
// level of the cost cache under the search's level, and solves again under
// another level.
// RUN: rm -rf %t.zero && mkdir -p %t.zero
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.zero module-name=zero" --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide finish-fraction=0 finish-level=2 search-rollouts=10 unit-estimates=none" --distributed-print-kernel-costs="unit-plans=guide finish-level=2" --distributed-print-kernel-costs="unit-plans=guide" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=HANDOFF
// RUN: cat %t.zero/zero-*/Main/info.json | FileCheck %s --check-prefix=FINISH_ZERO
// RUN: cat %t.zero/zero-*/Main/info.json | FileCheck %s --check-prefix=NO_CHARGES
// FINISH_ZERO: "finishing":{"finish_time":{{[^,]+}},"plans":1,
// FINISH_ZERO-SAME: "winner_units":[{"cost":{{[0-9.e+-]+}},"level":2,
// HANDOFF: plan guide level 2 {{[0-9:,;-]+}} cached
// HANDOFF: plan guide level 1 {{[0-9:,;-]+}}{{$}}
// no_charges: the same run reads no unit charges (unit-estimates=none), yet
// its repairs estimated gains.
// NO_CHARGES-NOT: "charges"
// NO_CHARGES: "estimates":{"gains":{{[1-9][0-9]*}},
// NO_CHARGES-NOT: "charges"

// A guide unit's part names its source, its plan and its frontier member.
// RUN: cat %t.guide/guide-*/Candidates/1/parts.json | FileCheck %s --check-prefix=GUIDE_PARTS
// GUIDE_PARTS: "kind":"unit"
// GUIDE_PARTS-SAME: "member":{{[0-9]+}}
// GUIDE_PARTS-SAME: "plan":"{{[^"]+}}"
// GUIDE_PARTS-SAME: "source":"guide"

// fixed: under the fixed plans the same search has no frontier counters and
// no finishing phase.
// RUN: rm -rf %t.fixed && mkdir -p %t.fixed
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.fixed module-name=fixed" --verify-each --distributed-search-strategies="strategy=lns unit-plans=fixed part-cache=check search-rollouts=20" %s -o /dev/null
// RUN: cat %t.fixed/fixed-*/Main/info.json | FileCheck %s --check-prefix=FIXED
// RUN: cat %t.fixed/fixed-*/Candidates/1/parts.json | FileCheck %s --check-prefix=FIXED_PARTS
// FIXED: "lns":{
// FIXED-NOT: "units"
// FIXED-NOT: "finishing"
// FIXED-NOT: "winner_units"
// FIXED_PARTS: "kind":"unit"
// FIXED_PARTS-SAME: "source":"fixed"
// FIXED_PARTS-NOT: "plan"

// odd_prime: on a mesh with an axis of 3 every unit price fails, since flat
// plans take only digits of 2. That is a bad candidate, not a refusal, so the
// search fails on its first plan rather than calling every plan infeasible.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide search-rollouts=10" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ODD_PRIME
// ODD_PRIME: error: distributed-search-strategies: lns candidate 1 (plan []) can't be priced: {{.*}}not yet implemented: flat plans over odd primes
// ODD_PRIME-NOT: no viable candidate

// below_tile: a budget below every unit's tile fits no layout, which refuses
// the unit, the one refusal under the guide: every plan is infeasible.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=guide unit-budget-doublings=-1 search-rollouts=10" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// BELOW_TILE: error: distributed-search-strategies: no viable candidate found {{.*}}the unit's budget of {{[0-9]+}} bytes per device is below its unreplicated tile

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
