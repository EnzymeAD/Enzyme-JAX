// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=testmod" --distributed-search-strategies="search-strategy=beam beam-size=200 check-parts=all" %s -o /dev/null
// RUN: find %t.dir/testmod-*/Candidates -mindepth 1 -maxdepth 1 | wc -l | FileCheck %s --check-prefix=CANDIDATECOUNT
// RUN: find %t.dir/testmod-*/Candidates -name info.json | wc -l | FileCheck %s --check-prefix=INFOCOUNT
// RUN: find %t.dir/testmod-*/Candidates -name parts.json | wc -l | FileCheck %s --check-prefix=PARTSCOUNT
// RUN: cat %t.dir/testmod-*/Candidates/13/info.json | FileCheck %s --check-prefix=WINNERINFO
// RUN: cat %t.dir/testmod-*/Candidates/13/parts.json | FileCheck %s --check-prefix=WINNERPARTS
// RUN: cat %t.dir/testmod-*/Candidates/4/parts.json | FileCheck %s --check-prefix=PARENTPARTS
// RUN: cat %t.dir/testmod-*/Candidates/4/info.json | FileCheck %s --check-prefix=PARENTINFO

// The search runs with check-parts=all, which fails it if any candidate's
// parts read from the search's decisions differ from the parts read from its
// IR with the decisions applied (see search_leaf_parts.mlir).

// This module is the same tiny 2-logical-axis fixture
// search_candidate_uid_lineage.mlir uses (reused for its shape only, per this
// suite's convention); search over it is deterministic, and its winner is
// always uid 13 (also pinned by search_logging_main_info.mlir's
// best_candidate_uid check), so hardcoding that uid's directory below is
// stable across runs.

// Every one of the search's 12 scored candidates gets its own
// Candidates/<uid>/ directory with both files, not only the winner or the
// candidates that finalize: a candidate that never becomes anyone's parent
// still helps reconstruct what the search tried.
// CANDIDATECOUNT: 12
// INFOCOUNT: 12
// PARTSCOUNT: 12

// uid 13's info.json. llvm::json sorts keys alphabetically, so this pins the
// exact, complete content for this fixture's winning candidate, not a partial
// match (scored_at_ms varies run to run, so it alone is matched loosely).
// heuristic_score is the negation of summary.total_time, the sum of the
// candidate's part prices, so the exact-text pin also cross-checks the two
// literals against each other. This candidate fully serializes both logical
// axes within one device (see the PARENTINFO comment below), so no
// communication remains: both of the program's 2 edges are identities and
// there are 0 collectives. Its two dot_generals are 1x2 . 2x1, flops=4
// bytes=20 each (ComputeCost.cpp); at the mesh's device_flops=1e15/
// device_mem_bandwidth=1e18 (SI, so F=1e6 FLOP/ns, M=1e9 bytes/ns
// internally), each takes 4/1e6 = 4e-06 ns, 8e-06 ns in all. The doubles are
// matched to six digits, as the printed tail of a sum is noise. It is the last
// (12th) of this deterministic search's candidates to be scored, and the best
// score seen is its own. Both of this fixture's logical axes (logging_id 1
// and 2, per Main/logical_axes.json) end up bound to a device_local_axis
// factor here: "fully serializes both logical axes within one device" is
// exactly this candidate keeping both axes off the physical mesh.
// WINNERINFO: {"axis_bindings":[{"logging_id":1,"physical_factors":["!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"]},{"logging_id":2,"physical_factors":["!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"]}],"heuristic_score":-{{(7\.99999[0-9]*|8\.0+)}}e-06,"num_collectives":0,"num_edges":2,"parent_uid":4,"priced_ok":true,"running_best_score":-{{(7\.99999[0-9]*|8\.0+)}}e-06,"scored_at_ms":{{[0-9]+}},"scored_sequence":12,"summary":{"communication_time":0,"compute_time":{{(7\.99999[0-9]*|8\.0+)}}e-06,"total_time":{{(7\.99999[0-9]*|8\.0+)}}e-06},"uid":13}

// uid 13's parts.json: both edges are identities and are omitted from the
// collectives, and the two dot_generals are kernels, each priced 4e-06 ns.
// WINNERPARTS: {"collectives":[],"identity_edges":[0,1],"kernels":[{"body_ops":["stablehlo.dot_general"],"cache":"hit","kind":"kernel","latency":{{(3\.99999[0-9]*|4\.0+)}}e-06,"local_inputs":["tensor<1x2xf32>","tensor<2x1xf32>"],"local_outputs":["tensor<1x1xf32>"],"location":"loc({{[^)]*}})","multiplicity":1,"slots":"[L2]"},{"body_ops":["stablehlo.dot_general"],"cache":"hit","kind":"kernel","latency":{{(3\.99999[0-9]*|4\.0+)}}e-06,

// uid 13's parent (uid 4) has real communication (one logical axis is
// serialized within a device, the other is sharded across the physical mesh),
// so this test also covers a candidate with a collective. The sharded
// contraction's 2-way all-reduce of a single f32 (4 bytes) costs the default
// launchLatency + roundLatency + round(4/bandwidth) = 5000 + 1000 + 0 = 6000ns
// (search_collective_cost_score.mlir has the general formula), which
// dominates: the first dot_general runs on 1x2 . 2x1 per device (4e-06 ns) and
// the second, whose contraction is sharded, on the 1x1 . 1x1 partials (2e-06
// ns), so the compute is 6e-06 ns and the total is 6000.000006. It is the 3rd
// candidate scored, and that is still the best score seen at that point. This
// candidate's logging_id 2 axis is bound to a physical_comm_axis factor: that
// axis is the one this candidate ships across the physical mesh, matching its
// real communication (its child, uid 13 above, binds the same axis to a
// device_local_axis factor instead).
// PARENTINFO: {"axis_bindings":[{"logging_id":1,"physical_factors":["!axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>"]},{"logging_id":2,"physical_factors":["!axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>"]}],"heuristic_score":-6000.00000{{[0-9]*}},"num_collectives":1,"num_edges":2,"parent_uid":1,"priced_ok":true,"running_best_score":-6000.00000{{[0-9]*}},"scored_at_ms":{{[0-9]+}},"scored_sequence":3,"summary":{"communication_time":6000,"compute_time":6.00000{{[0-9]*}}e-06,"total_time":6000.00000{{[0-9]*}}},"uid":4}
// PARENTPARTS: {"collectives":[{"cache":"{{hit|miss}}","cost":6000,"kind":"collective","location":"loc({{[^)]*}})","multiplicity":1,"normal_form":["mesh0.0: extent 2 stride 1 in reduced out replicate => all-reduce","mesh1.0: extent 2 stride 1 in replicate out replicate => no-op","reduction: add","payload bytes: 4"]}],"identity_edges":[0],

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0, %1 : tensor<1x1xf32>, tensor<1x1xf32>
  }
}
