// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/greedy module-name=m" --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300 lns-repairs=greedy" %s -o /dev/null
// RUN: cat %t.dir/greedy/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_GREEDY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/regret module-name=m" --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300 lns-repairs=regret" %s -o /dev/null
// RUN: cat %t.dir/regret/m-*/Main/info.json | FileCheck %s --check-prefix=ONLY_REGRET
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/all module-name=m" --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300" %s -o /dev/null
// RUN: test "$(sed -n 's/.*"estimates":{"gains":\([0-9]*\),.*"moves":\([0-9]*\),.*"repairs":{"greedy":{"used":\([0-9]*\)},"random":{"used":\([0-9]*\)},"regret":{"used":\([0-9]*\)}}.*/\1 \2 \3 \4 \5/p' %t.dir/all/m-*/Main/info.json | awk '{ print ($3 + $4 + $5 == $2) && ($2 > 0) && ($1 > 0) }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300 search-seed=3 log-progress=true" %s > %t.first 2>&1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300 search-seed=3 log-progress=true" %s > %t.second 2>&1
// RUN: FileCheck %s --check-prefix=SAME_SEED < %t.first
// RUN: diff %t.first %t.second
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir/check module-name=m" --verify-each --distributed-search-strategies="strategy=lns search-rollouts=40 search-moves=300 part-cache=check" %s -o /dev/null
// RUN: cat %t.dir/check/m-*/Main/info.json | FileCheck %s --check-prefix=CHECK_READS

// The LNS's repairs selected by lns-repairs, with every destroy. Each case is
// named by its check prefix. Checks are relations between Main/info.json's
// counters, not search outcomes; each search's winner is applied and verified
// (--verify-each). Main/info.json sorts its keys, so `estimates` comes before
// `moves` and `repairs` after it.
//
// The program is search_lns_destroys.mlir's (two dots, the second's result
// negated), on two link classes, so the gains the estimates give depend on
// the link a group is assumed to keep.

// Each single repair: every move used it and no other, and it estimated
// gains.
// ONLY_GREEDY: "estimates":{"gains":{{[1-9][0-9]*}},
// ONLY_GREEDY-SAME: "moves":[[MOVES:[1-9][0-9]*]],
// ONLY_GREEDY-SAME: "repairs":{"greedy":{"used":[[MOVES]]},"random":{"used":0},"regret":{"used":0}}
// ONLY_REGRET: "estimates":{"gains":{{[1-9][0-9]*}},
// ONLY_REGRET-SAME: "moves":[[MOVES:[1-9][0-9]*]],
// ONLY_REGRET-SAME: "repairs":{"greedy":{"used":0},"random":{"used":0},"regret":{"used":[[MOVES]]}}

// ALL (the shell test above): with every repair enabled, the repairs' uses
// sum to the moves, and gains were estimated.

// Two searches with every operator and one seed print the same winner and
// counters.
// SAME_SEED: distributed-search-strategies: lns: {{[0-9]+}} rollouts, {{[0-9]+}} moves,

// CHECK (the last search): with every operator under part-cache=check, every
// part a gain estimate reads from the median part cache equals a fresh read,
// or the search fails. The estimates computed gains and hit the median cache,
// so the check had reads to compare.
// CHECK_READS: "estimates":{"gains":{{[1-9][0-9]*}},
// CHECK_READS-SAME: "median_part_cache":{"hits":{{[1-9][0-9]*}},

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
