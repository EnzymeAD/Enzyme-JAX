// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/blamed module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=blamed lns-repairs=random" %s -o /dev/null
// RUN: cat %t.dir/blamed/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_BLAMED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/group module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=color-group" %s -o /dev/null
// RUN: cat %t.dir/group/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_GROUP
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/neighborhood module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=operator-neighborhood" %s -o /dev/null
// RUN: cat %t.dir/neighborhood/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_NEIGHBORHOOD
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/all module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=random,blamed,opportunity,color-group,operator-neighborhood,fix" %s -o /dev/null
// RUN: test "$(sed -n 's/.*"destroys":{"blamed":{"unavailable":[0-9]*,"used":\([0-9]*\)},"color-group":{"unavailable":[0-9]*,"used":\([0-9]*\)},"fix":{"unavailable":[0-9]*,"used":\([0-9]*\)},"operator-neighborhood":{"unavailable":[0-9]*,"used":\([0-9]*\)},"opportunity":{"unavailable":[0-9]*,"used":\([0-9]*\)},"random":{"unavailable":[0-9]*,"used":\([0-9]*\)}}.*"moves":\([0-9]*\),.*/\1 \2 \3 \4 \5 \6 \7/p' %t.dir/all/m-*/Main/info.json | awk '{ print ($1 + $2 + $3 + $4 + $5 + $6 == $7) && ($7 > 0) }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/opportunity module-name=m" --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=opportunity,random" %s -o /dev/null
// RUN: cat %t.dir/opportunity/m-*/Main/info.json | FileCheck %s --check-prefix=WITH_OPPORTUNITY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=random,blamed,opportunity,color-group,operator-neighborhood,fix search-seed=5 log-progress=true" %s > %t.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=40 search-moves=300 lns-destroys=random,blamed,opportunity,color-group,operator-neighborhood,fix search-seed=5 log-progress=true" %s > %t.second 2>&1
// RUN: FileCheck %s --check-prefix=SAME_SEED < %t.first
// RUN: diff <(sed 's/, [0-9.]* s CPU$//' %t.first) <(sed 's/, [0-9.]* s CPU$//' %t.second)

// The LNS's destroys selected by lns-destroys. Each case is named by its check
// prefix. Checks are relations between Main/info.json's counters, not search
// outcomes; each search's winner is applied and verified (--verify-each).
// Main/info.json sorts its keys, so `destroys` comes before `moves` and
// `repairs` after it.
//
// The program is print_lns_heuristics.mlir's (two dots, the second's result
// negated), on two link classes, so the plans the search meets communicate on
// links of different speeds and the blamed destroy ranks nonzero blame.

// Each single destroy: every move used it and no other.
// ONLY_BLAMED: "destroys":{"blamed":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]},"color-group":{"unavailable":0,"used":0},"fix":{"unavailable":0,"used":0},"operator-neighborhood":{"unavailable":0,"used":0},"opportunity":{"unavailable":0,"used":0},"random":{"unavailable":0,"used":0}}
// ONLY_BLAMED-SAME: "moves":[[MOVES]],
// ONLY_BLAMED-SAME: "repairs":{"greedy":{"used":0},"random":{"used":[[MOVES]]},"regret":{"used":0}}
// ONLY_GROUP: "destroys":{"blamed":{"unavailable":0,"used":0},"color-group":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]},"fix":{"unavailable":0,"used":0},"operator-neighborhood":{"unavailable":0,"used":0},"opportunity":{"unavailable":0,"used":0},"random":{"unavailable":0,"used":0}}
// ONLY_GROUP-SAME: "moves":[[MOVES]],
// ONLY_NEIGHBORHOOD: "destroys":{"blamed":{"unavailable":0,"used":0},"color-group":{"unavailable":0,"used":0},"fix":{"unavailable":0,"used":0},"operator-neighborhood":{"unavailable":0,"used":[[MOVES:[1-9][0-9]*]]},"opportunity":{"unavailable":0,"used":0},"random":{"unavailable":0,"used":0}}
// ONLY_NEIGHBORHOOD-SAME: "moves":[[MOVES]],

// The opportunity destroy, beside random: the first dot's three axes all
// conflict, so on the two mesh digits a plan sharding two of them blocks the
// third, which the destroy then clears a group for. It is used, and its
// searches' winners apply.
// WITH_OPPORTUNITY: "opportunity":{"unavailable":{{[0-9]+}},"used":{{[1-9][0-9]*}}}

// ALL (the shell test above): with every destroy enabled, the destroys' uses
// sum to the moves. (search_lns_repairs.mlir checks the repairs' sum.)

// Two searches with every destroy and one seed print the same winner and
// counters, all but the end line's CPU seconds.
// SAME_SEED: distributed-search-strategies: lns: {{[0-9]+}} rollouts, {{[0-9]+}} moves,

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1024x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1024x2xf32>, tensor<2x1024xf32>) -> tensor<1024x1024xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    %2 = stablehlo.negate %1 : tensor<1x1xf32>
    return %0, %2 : tensor<1024x1024xf32>, tensor<1x1xf32>
  }
}
