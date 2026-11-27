// The plan search prices derivation units by the sparse deriver under
// unit-plans=sparse: each query reads units from an archive of first answers
// at its own links. The input is search_lns_guide.mlir's batched 8-point fft
// on a 2x2 mesh whose two axes have different links. No price, plan, count or
// winner is pinned.

// sparse: the search runs with every cached part read again and compared
// (part-cache=check), every atom a canonical key priced also priced by its
// positional key (atom-key=check), and every unit the search prices checked
// against its plan text priced afresh (check-unit-prices); a difference in
// any of them fails the search, so its success says they all agreed.
// RUN: rm -rf %t.sparse && mkdir -p %t.sparse
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.sparse module-name=sparse" --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse part-cache=check atom-key=check check-unit-prices=true search-rollouts=20" %s -o /dev/null

// Every unit has a plan within its budget, widened where it must be, so no
// plan is infeasible. There is no finishing phase, and the winner's one unit
// is listed with its plan text as the search priced it.
// RUN: cat %t.sparse/sparse-*/Main/info.json | FileCheck %s --check-prefix=SPARSE
// RUN: cat %t.sparse/sparse-*/Main/info.json | FileCheck %s --check-prefix=NO_FINISH
// SPARSE: "cpu_seconds":{{.*}}"units":{"sparse":{{[0-9.e-]+}}}
// SPARSE-SAME: "infeasible":0,
// SPARSE-SAME: "winner_units":[{"cost":{{[0-9.e+-]+}},"location":"{{.*}}","plan":"{{[^"]+}}","source":"sparse"}]

// counters: each query answered units and kept at least one archive key, and
// no more keys than its answers and their doublings could add; each answer
// prices its plan again with steps, so the deriver priced at least as many
// plans as it answered units.
// RUN: sed -n 's/.*"units":{"answers":\([0-9]*\),"archive_keys":\([0-9]*\),"median":{"answers":\([0-9]*\),"archive_keys":\([0-9]*\),"widened":\([0-9]*\),"work":{[^}]*"plans_priced":\([0-9]*\),[^}]*}},"widened":\([0-9]*\),"work":{[^}]*"plans_priced":\([0-9]*\),.*/\1 \2 \7 \8 \3 \4 \5 \6/p' %t.sparse/sparse-*/Main/info.json | awk '{ print "main answers", ($1 > 0 ? "some" : "none"), "keys", ($2 >= 1 && $2 <= $1 + $3 ? "within" : "beyond"), "plans", ($4 >= $1 ? "within" : "below"); print "median answers", ($5 > 0 ? "some" : "none"), "keys", ($6 >= 1 && $6 <= $5 + $7 ? "within" : "beyond"), "plans", ($8 >= $5 ? "within" : "below") }' | FileCheck %s --check-prefix=COUNTERS
// COUNTERS: main answers some keys within plans within
// COUNTERS-NEXT: median answers some keys within plans within

// NO_FINISH: "lns":{
// NO_FINISH-NOT: "finishing"

// A sparse unit's part names its source and its plan text.
// RUN: cat %t.sparse/sparse-*/Candidates/1/parts.json | FileCheck %s --check-prefix=PARTS
// PARTS: "kind":"unit"
// PARTS-SAME: "plan":"{{[^"]+}}"
// PARTS-SAME: "source":"sparse"

// below_tile: a budget below every unit's tile fits no layout, which refuses
// the unit, the one refusal under the sparse deriver: every plan is
// infeasible.
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns unit-plans=sparse unit-budget-doublings=-1 search-rollouts=10" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// BELOW_TILE: error: distributed-search-strategies: no viable candidate found {{.*}}the unit's budget of 2^-1 times its unreplicated tile fits no layout

func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  return %0 : tensor<4x8xcomplex<f32>>
}
